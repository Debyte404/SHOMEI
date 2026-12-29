"""Check docs/CLAIMS.md and docs/EVIDENCE.md against the recorded results.

Run from the repository root using only the Python standard library:

    python -m scripts.verify_claims

The script checks claim/evidence cross-references, relative links in the new
records, and recomputes every canonical value in CLAIMS.md from the archived
reports and CSV files.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import statistics
from pathlib import Path

from scripts.check_lean import THEOREMS
from scripts.verify_external_baseline import check_pass as check_external_pass
from scripts.verify_open3d_calibration import load_folder, pooled, recommendation
from scripts.verify_paired_results import DEADLINE_MS, checked_passes
from scripts.verify_unseen_scenes import check_pass as check_unseen_pass

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CLAIMS_PATH = DOCS / "CLAIMS.md"
EVIDENCE_PATH = DOCS / "EVIDENCE.md"
EXPECTED_CLAIMS = tuple(f"C{i:02d}" for i in range(1, 20))
NATIVE_METHODS = (
    "mutual", "fast_filter", "certificate_refit", "native_filter",
    "native_shortlist_refit_unscreened", "native_shortlist_refit_three",
    "native_shortlist_refit_forward", "native_shortlist_refit_large",
)
NATIVE_POLICIES = NATIVE_METHODS[4:]
REVIEW_FOLDERS = (ROOT / "results/review_768", ROOT / "results/review_768_replay")
NATIVE_FOLDERS = (ROOT / "results/native_review", ROOT / "results/native_review_replay")
EXTERNAL_FOLDERS = (ROOT / "results/open3d_baseline", ROOT / "results/open3d_baseline_replay")
UNSEEN_FOLDERS = (ROOT / "results/unseen_scenes", ROOT / "results/unseen_scenes_replay")
CALIBRATION_FOLDERS = (ROOT / "results/open3d_dev_calibration",
                       ROOT / "results/open3d_dev_calibration_replay")


def fail(message):
    raise ValueError(message)


def parse_claims():
    rows = {}
    for line in CLAIMS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| C"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 4:
            fail(f"malformed claim row: {line}")
        claim_id, claim, value, evidence = cells
        if claim_id in rows:
            fail(f"duplicate claim id {claim_id}")
        rows[claim_id] = (claim, value, evidence)
    if tuple(rows) != EXPECTED_CLAIMS:
        fail(f"claim ids changed: {tuple(rows)}")
    return rows


def parse_evidence_sections():
    text = EVIDENCE_PATH.read_text(encoding="utf-8")
    return set(re.findall(r"^#{2,3}\s+(\d+(?:\.\d+)?)\b", text, flags=re.M))


def check_links(path):
    for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target = target.split("#", 1)[0]
        if target and not (path.parent / target).exists():
            fail(f"{path.name}: broken relative link {target}")


def require(claim_id, value, token):
    if token not in value:
        fail(f"{claim_id}: expected token {token!r} in {value!r}")


def check_fixed_cap(claims):
    rows = list(csv.DictReader((ROOT / "docs/paper/fixed_work.csv").open(
        encoding="utf-8", newline="")))
    if len(rows) != 3768:
        fail("fixed_work.csv row count changed")
    n = len(rows)

    def total(column):
        return sum(int(row[column]) for row in rows)

    values = {key: claims[key][1] for key in ("C01", "C02", "C03", "C04")}
    unscreened, screened = total("unscreened_generated"), total("screened_generated")
    for token in (f"{100 * unscreened / n:.2f}%", f"({unscreened:,}/{n:,})",
                  f"{100 * screened / n:.2f}%", f"({screened:,}/{n:,})"):
        require("C01", values["C01"], token)

    forward = total("three_forward")
    recovered = sum(int(r["three_forward"]) > int(r["unscreened_forward"]) for r in rows)
    lost = sum(int(r["three_forward"]) < int(r["unscreened_forward"]) for r in rows)
    for token in (f"{total('unscreened_forward'):,}", f"{forward:,}",
                  f"+{recovered}/-{lost}", f"+{100 * (forward - total('unscreened_forward')) / n:.2f} pp"):
        require("C02", values["C02"], token)

    for token in (f"{total('three_oracle'):,}", f"{100 * total('three_oracle') / n:.2f}%",
                  f"{total('twelve_oracle'):,}", f"{100 * total('twelve_oracle') / n:.2f}%",
                  f"{total('three_ranked'):,}", f"{total('twelve_ranked'):,}",
                  f"{total('three_refit'):,}", f"{total('twelve_refit'):,}"):
        require("C03", values["C03"], token)

    gained = sum(int(r["split_refit"]) > int(r["split_ranked"]) for r in rows)
    lost_split = sum(int(r["split_refit"]) < int(r["split_ranked"]) for r in rows)
    for token in (f"{total('split_ranked'):,}", f"{total('twelve_ranked'):,}",
                  f"{total('split_refit'):,}", f"{total('twelve_refit'):,}",
                  f"+{gained}/-{lost_split}"):
        require("C04", values["C04"], token)


def _review_data():
    (first, replay), _ = checked_passes(REVIEW_FOLDERS)
    return first, replay


def check_timed(claims):
    first, replay = _review_data()
    method_order = ("mutual", "fast_filter", "certificate_refit", "native_filter",
                    "native_stream_768", "native_alternate4", "native_shortlist_refit_large")
    rows = []
    for method in method_order:
        values = [*first[method].values(), *replay[method].values()]
        on_time = sum(row[0] for row in values)
        rows.append((method, on_time, 100 * on_time / len(values),
                     sum(row[1] > DEADLINE_MS for row in values)))
    value = claims["C05"][1]
    counts = " / ".join(f"{row[1]:,}" for row in rows)
    rates = " / ".join(f"{row[2]:.2f}%" for row in rows)
    if counts not in value or rates not in value:
        fail(f"C05: timed table values changed: {counts}; {rates}")

    split = "native_shortlist_refit_large"
    split_values = [*first[split].values(), *replay[split].values()]
    mutual_values = [*first["mutual"].values(), *replay["mutual"].values()]
    gained = sum(1 for key in first[split] if first[split][key][0] and not first["mutual"][key][0])
    gained += sum(1 for key in replay[split] if replay[split][key][0] and not replay["mutual"][key][0])
    lost = sum(1 for key in first[split] if first["mutual"][key][0] and not first[split][key][0])
    lost += sum(1 for key in replay[split] if replay["mutual"][key][0] and not replay[split][key][0])
    delta = (sum(row[0] for row in split_values) - sum(row[0] for row in mutual_values)) / 7536 * 100
    value = claims["C06"][1]
    for token in (f"+{gained:,} gained / -{lost:,} lost", f"{gained - lost} net",
                  f"+{delta:.2f} pp"):
        require("C06", value, token)

    scenes = sorted({key[0] for key in first["mutual"]})
    scene_stats = {}
    for scene in scenes:
        keys = [key for key in first["mutual"] if key[0] == scene]
        total = 2 * len(keys)
        split_on = sum(first[split][key][0] + replay[split][key][0] for key in keys)
        mutual_on = sum(first["mutual"][key][0] + replay["mutual"][key][0] for key in keys)
        scene_stats[scene] = (split_on, mutual_on, total)
    scene_diffs = [100 * (s - m) / t for s, m, t in scene_stats.values()]
    total_all = sum(t for _, _, t in scene_stats.values())
    loo = [100 * (sum(s for name, (s, _, _) in scene_stats.items() if name != scene)
                  - sum(m for name, (_, m, _) in scene_stats.items() if name != scene))
           / sum(t for name, (_, _, t) in scene_stats.items() if name != scene)
           for scene in scenes]
    for token in (f"{min(scene_diffs):.2f}-{max(scene_diffs):.2f} pp",
                  f"{statistics.mean(scene_diffs):.2f} pp",
                  f"{min(loo):.2f}-{max(loo):.2f} pp"):
        require("C06", value, token)
    if abs(100 * (sum(s for s, _, _ in scene_stats.values())
                  - sum(m for _, m, _ in scene_stats.values())) / total_all - delta) > 0.01:
        fail("C06: weighted and total deltas disagree")

    wins = ties = losses = six_split = six_mutual = both_fail = 0
    pair_keys = sorted({key[:3] for key in first["mutual"]})
    for pair in pair_keys:
        def pair_total(method):
            return sum(first[method][key][0] for key in first[method] if key[:3] == pair) + \
                   sum(replay[method][key][0] for key in replay[method] if key[:3] == pair)
        s, m = pair_total(split), pair_total("mutual")
        if s > m:
            wins += 1
        elif s < m:
            losses += 1
        else:
            ties += 1
        six_split += s == 6
        six_mutual += m == 6
        both_fail += s == 0 and m == 0
    value = claims["C07"][1]
    for token in (f"{wins} / {ties} / {losses}", f"{six_split} vs {six_mutual}",
                  f"on {both_fail}"):
        require("C07", value, token)

    rows_all = []
    for folder in REVIEW_FOLDERS:
        with gzip.open(folder / "pairs.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            rows_all.extend(row for row in csv.DictReader(stream) if row["method"] == split)

    def threshold(rotation, translation):
        count = sum(
            bool(row["rotation_error_deg"]) and float(row["rotation_error_deg"]) <= rotation
            and float(row["translation_error_m"]) <= translation
            and float(row["verify_ms"]) <= DEADLINE_MS for row in rows_all)
        return count, 100 * count / len(rows_all)

    joint = [threshold(5, 0.10), threshold(10, 0.20), threshold(15, 0.30)]
    translation_only = threshold(15, 0.10)[1]
    rotation_only = threshold(5, 0.30)[1]
    value = claims["C10"][1]
    if " / ".join(f"{rate:.2f}%" for _, rate in joint) not in value:
        fail("C10: threshold sweep changed")
    for token in (f"{translation_only:.2f}%", f"{rotation_only:.2f}%"):
        require("C10", value, token)


def check_native(claims):
    first, replay = checked_passes(NATIVE_FOLDERS, methods=NATIVE_METHODS)[0]
    rows = {}
    for method in NATIVE_POLICIES:
        values = [*first[method].values(), *replay[method].values()]
        on_time = sum(row[0] for row in values)
        late = sum(row[1] > DEADLINE_MS for row in values)
        rows[method] = (on_time, 100 * on_time / len(values), late)
    value = claims["C08"][1]
    expected = [(0, "42.06% (3,170)"), (1, "50.88% (3,834)"),
                (2, "50.85% (3,832)"), (3, "50.38% (3,797)")]
    for index, token in expected:
        on_time, rate, late = rows[NATIVE_POLICIES[index]]
        if f"{rate:.2f}% ({on_time:,})" != token or late != 1:
            fail(f"C08: native row {NATIVE_POLICIES[index]} changed: {rows[NATIVE_POLICIES[index]]}")
        require("C08", value, token)
    if "1 late in 7,536" not in value:
        fail("C08: late summary changed")

    def deltas(newer, older):
        gained = lost = 0
        for p in (first, replay):
            for key in p[newer]:
                delta = int(p[newer][key][0]) - int(p[older][key][0])
                if delta > 0:
                    gained += 1
                elif delta < 0:
                    lost += 1
        return gained, lost

    screen_gain, screen_loss = deltas(
        "native_shortlist_refit_forward", "native_shortlist_refit_unscreened")
    split_gain, split_loss = deltas(
        "native_shortlist_refit_large", "native_shortlist_refit_forward")
    screen_delta = (rows["native_shortlist_refit_forward"][0]
                    - rows["native_shortlist_refit_unscreened"][0]) / 7536 * 100
    value = claims["C09"][1]
    for token in (f"+{screen_gain}/-{screen_loss}", f"+{screen_delta:.2f} pp",
                  f"+{split_gain}/-{split_loss}"):
        require("C09", value, token)


def check_fragment(claims):
    with (ROOT / "results/fragment_heldout_full/candidates.csv").open(
            encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 7119:
        fail("fragment candidate count changed")
    value = claims["C11"][1]
    for benchmark, pair_token, clique_token in (("3DMatch", "36.09%", "63.63%"),
                                                ("3DLoMatch", "47.07%", "84.69%")):
        subset = [row for row in rows if row["benchmark"] == benchmark]
        pair_mean = 100 * statistics.mean(int(row["pair_bound"]) / int(row["n"]) for row in subset)
        clique_mean = 100 * statistics.mean(int(row["clique_bound"]) / int(row["n"]) for row in subset)
        if f"{pair_mean:.2f}%" != pair_token or f"{clique_mean:.2f}%" != clique_token:
            fail(f"C11: bound means changed for {benchmark}")
        require("C11", value, pair_token)
        require("C11", value, clique_token)
    clique_excluded = sum(int(row["n"]) - int(row["clique_bound"]) < 0.25 * int(row["n"]) for row in rows)
    pair_excluded = sum(int(row["n"]) - int(row["pair_bound"]) < 0.25 * int(row["n"]) for row in rows)
    if (clique_excluded, pair_excluded) != (4542, 0):
        fail(f"C11: exclusion counts changed: {clique_excluded}, {pair_excluded}")
    for token in ("7,119", "4,542", "0 by pairs"):
        require("C11", value, token)

    report = json.loads((ROOT / "results/fragment_heldout_full/report.json").read_text(encoding="utf-8"))
    selector = report["summary"]["3DLoMatch"]["selectors"]
    best = 100 * selector["clique_selector"]["pose_success_rate"]
    raw = 100 * selector["fixed_fcgf"]["pose_success_rate"]
    value = claims["C12"][1]
    if f"{best:.2f}%" != "28.90%" or f"{raw:.2f}%" != "29.38%":
        fail(f"C12: selector values changed: {best:.2f}, {raw:.2f}")
    for token in (f"{best:.2f}%", f"{raw:.2f}%"):
        require("C12", value, token)

    failure = json.loads((ROOT / "results/failure_audit_heldout/report.json").read_text(encoding="utf-8"))
    counts = failure["counts"]
    failed = failure["trials"] - counts["success"]
    expected = (failed, counts["correct_candidate_discarded"],
                counts["correct_candidate_later"], counts["reference_top1_refit_works"],
                counts["reference_top1_refit_fails"])
    if expected != (4111, 1995, 296, 355, 1465):
        fail(f"C13: failure counts changed: {expected}")
    for token in ("4,111", "1,995", "296", "355", "1,465"):
        require("C13", claims["C13"][1], token)

    violations = sum(not (int(row["pair_bound"]) < int(row["clique_bound"])
                          <= int(row["n"]) - max(int(row["reference_inliers"]), int(row["fit_inliers"])))
                     for row in rows)
    if violations != 0:
        fail(f"C18: {violations} certificate bound violations")
    if "0 reference or fitted inlier violations across 7,119 maps" not in claims["C18"][1]:
        fail("C18: canonical value changed")


def check_external(claims):
    first = check_external_pass(EXTERNAL_FOLDERS[0])
    replay = check_external_pass(EXTERNAL_FOLDERS[1])
    order = ("native_shortlist_refit_large", "mutual", "open3d_ransac_pool_edge",
             "open3d_ransac_edge", "open3d_ransac", "open3d_fgr")
    rows = []
    for method in order:
        values = [*first[method].values(), *replay[method].values()]
        on_time = sum(row[0] and row[1] <= DEADLINE_MS for row in values)
        rows.append((method, 100 * on_time / len(values), on_time,
                     sum(row[1] > DEADLINE_MS for row in values)))
    value = claims["C14"][1]
    labels = ("native", "mutual", "pool+edge", "edge", "RANSAC", "FGR")
    for (method, rate, on_time, late), label in zip(rows, labels):
        token = f"{label} {rate:.2f}% ({on_time:,})"
        require("C14", value, token)
    late_string = "/".join(f"{row[3]:,}" for row in rows)
    if late_string != "0/20/11/955/757/2,634":
        fail(f"C14: late counts changed: {late_string}")
    require("C14", value, late_string)

    tables = [pooled([load_folder(folder)]) for folder in CALIBRATION_FOLDERS]
    single = [recommendation(table) for table in tables]
    combined = recommendation(pooled([load_folder(folder) for folder in CALIBRATION_FOLDERS]))
    def caps(rec):
        return f"{rec['open3d_ransac']} / {rec['open3d_ransac_edge']} / {rec['open3d_ransac_pool_edge']}"
    if (caps(single[0]), caps(single[1]), caps(combined)) != (
            "20 / 4096 / 5120", "20 / 3584 / 5120", "20 / 4096 / 5120"):
        fail(f"C15: calibration recommendations changed: {single}, {combined}")
    for token in (caps(single[0]), caps(single[1]), f"pooled {caps(combined)}"):
        require("C15", claims["C15"][1], token)


def check_unseen(claims):
    first, pairs = check_unseen_pass(UNSEEN_FOLDERS[0])
    replay, replay_pairs = check_unseen_pass(UNSEEN_FOLDERS[1])
    if pairs != replay_pairs or len(pairs) != 325:
        fail("unseen-scene pair set changed")
    order = ("native_shortlist_refit_large", "fast_filter", "mutual")
    rows = []
    for method in order:
        values = [*first[method].values(), *replay[method].values()]
        on_time = sum(row[0] and row[1] <= DEADLINE_MS for row in values)
        rows.append((100 * on_time / len(values), on_time, len(values),
                     sum(row[1] > DEADLINE_MS for row in values)))
    value = claims["C16"][1]
    labels = ("native", "fast filter", "mutual")
    for (rate, on_time, total, late), label in zip(rows, labels):
        token = f"{label} {rate:.2f}% ({on_time:,}/{total:,})"
        require("C16", value, token)
    late_string = "/".join(str(row[3]) for row in rows)
    if late_string != "2/415/8":
        fail(f"C16: late counts changed: {late_string}")
    require("C16", value, late_string)


def check_lean(claims):
    source = "\n".join(path.read_text(encoding="utf-8")
                       for path in sorted((ROOT / "lean/Shomei").glob("*.lean")))
    code = re.sub(r"/-.*?-/", "", source, flags=re.S)
    code = re.sub(r"--.*", "", code)
    if re.search(r"\b(sorry|admit|axiom)\b", code):
        fail("Lean source contains sorry/admit/axiom")
    if len(THEOREMS) != 24:
        fail(f"Lean theorem count changed: {len(THEOREMS)}")
    for token in ("24", "LEAN OK"):
        require("C17", claims["C17"][1], token)


def check_blender_room(claims):
    report = json.loads((ROOT / "results/blender_room/registration_report.json").read_text(
        encoding="utf-8"))
    settings = report["settings"]
    if (settings["queries"] != 768 or settings["voxel"] != 0.04
            or settings["epsilon"] != 0.08 or settings["seed"] != 42):
        fail("C19: Blender-room protocol settings changed")
    if report["width"] != 2400 or report["height"] != 1800:
        fail("C19: Blender-room render resolution changed")
    if report["raw_cloud_points"] != {"a": 13026, "b": 13098}:
        fail("C19: Blender-room cloud sizes changed")
    reference = report["reference_pose"]
    R_ref, t_ref = reference["R"], reference["t"]
    errors = {}
    for method in ("mutual", "native_shortlist_refit_large"):
        entry = report["methods"][method]
        if not entry["pose_found"] or not entry["pose_success"]:
            fail(f"C19: {method} did not pass in the recorded Blender-room run")
        rotation = entry["rotation"]
        # trace(R @ R_ref^T) in pure Python
        trace = 0.0
        for i in range(3):
            for k in range(3):
                trace += rotation[i][k] * R_ref[i][k]
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
        distance = math.sqrt(sum((entry["translation"][i] - t_ref[i]) ** 2 for i in range(3)))
        if abs(angle - entry["rotation_error_deg"]) > 1e-6:
            fail(f"C19: {method} rotation error inconsistent with saved matrix")
        if abs(distance - entry["translation_error_m"]) > 1e-6:
            fail(f"C19: {method} translation error inconsistent with saved vector")
        errors[method] = (angle, distance, entry["inliers"])
    native = errors["native_shortlist_refit_large"]
    mutual = errors["mutual"]
    value = claims["C19"][1]
    for token in (f"{native[0]:.2f}° / {native[1]:.4f} m",
                  f"{mutual[0]:.2f}° / {mutual[1]:.4f} m",
                  f"{native[2]} vs {mutual[2]} inliers", "both pass",
                  "768 queries", "0.08 m tolerance"):
        require("C19", value, token)
    for name in ("registration_board.png", "matches_board.png", "view_a.png", "view_b.png"):
        if not (ROOT / "results/blender_room" / name).is_file():
            fail(f"C19: missing Blender-room output {name}")


def main():
    claims = parse_claims()
    sections = parse_evidence_sections()
    for claim_id, (_, _, evidence) in claims.items():
        refs = re.findall(r"EVIDENCE\s+([\d.]+(?:\s*,\s*[\d.]+)*)", evidence)
        numbers = [number.strip() for group in refs for number in group.split(",")]
        if not numbers:
            fail(f"{claim_id}: no EVIDENCE section reference")
        for number in numbers:
            if number not in sections:
                fail(f"{claim_id}: missing EVIDENCE section {number}")
    for name in ("README.md", "CLAIMS.md", "EVIDENCE.md", "CRITIQUE.md"):
        check_links(DOCS / name)
    check_fixed_cap(claims)
    check_timed(claims)
    check_native(claims)
    check_fragment(claims)
    check_external(claims)
    check_unseen(claims)
    check_lean(claims)
    check_blender_room(claims)
    print(f"{len(claims)} claims, {len(sections)} evidence sections, links and values checked")


if __name__ == "__main__":
    main()
