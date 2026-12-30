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
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scripts.check_lean import THEOREMS, scan_sources
from scripts.verify_external_baseline import check_pass as check_external_pass
from scripts.verify_open3d_calibration import load_folder, pooled, recommendation
from scripts.verify_paired_results import DEADLINE_MS, checked_passes
from scripts.verify_unseen_scenes import check_pass as check_unseen_pass
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CLAIMS_PATH = DOCS / "CLAIMS.md"
EVIDENCE_PATH = DOCS / "EVIDENCE.md"
EXPECTED_CLAIMS = tuple(f"C{i:02d}" for i in range(1, 30))


def digest(path):
    """Return a SHA-256 digest without importing optional runtime dependencies."""
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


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


def check_tokens(claims, claim_id, *tokens):
    for token in tokens:
        require(claim_id, claims[claim_id][1], token)


def check_time_table(folders, order, native=False):
    """Check pooled timing rows in EVIDENCE, including scored counts and interpolated p99."""
    records = defaultdict(list)
    for folder in folders:
        with gzip.open(folder / "pairs.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] in order:
                    records[row["method"]].append(row)
    evidence = EVIDENCE_PATH.read_text(encoding="utf-8")
    for method, label in order.items():
        trials = records[method]
        elapsed = [float(r["verify_ms"]) for r in trials]
        scored = statistics.median(int(r["scored_hypotheses"]) for r in trials)
        good = sum(r["pose_success"] == "True" and t <= DEADLINE_MS for r, t in zip(trials, elapsed))
        late = sum(t > DEADLINE_MS for t in elapsed)
        row = f"| {label} | {good:,} | {100 * good / len(trials):.2f}% | {scored:g} | "
        if native:
            row += f"{statistics.median(elapsed):.3f} | {max(elapsed):.3f} | {late} |"
        else:
            p99 = statistics.quantiles(elapsed, n=100, method="inclusive")[-1]
            combined = statistics.median(t + float(r["match_ms"]) for r, t in zip(trials, elapsed))
            row += (f"{late} | {statistics.median(elapsed):.3f} | {p99:.3f} | "
                    f"{max(elapsed):.3f} | {combined:.3f} |")
        require(method, evidence, row)
    return records


def check_fixed_cap(claims):
    with (DOCS / "paper/fixed_work.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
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

    def changes(before, after, subset=rows):
        differences = Counter(int(r[after]) - int(r[before]) for r in subset)
        return differences[1], differences[-1]

    newly_retained = [r for r in rows if r["three_oracle"] == "0" and r["twelve_oracle"] == "1"]
    for stage in ("oracle", "ranked", "refit"):
        plus, minus = changes("three_" + stage, "twelve_" + stage)
        check_tokens(claims, "C03", f"+{plus}/-{minus}")
    winners = sum(int(r["twelve_ranked"]) for r in newly_retained)
    gains, _ = changes("three_refit", "twelve_refit", newly_retained)
    check_tokens(claims, "C03", f"among {len(newly_retained)} newly retained, "
                 f"{winners} correct S winners and {gains} refit gains")

    gained, lost_split = changes("split_ranked", "split_refit")
    selected_wrong = [r for r in rows if r["split_oracle"] == "1" and r["split_ranked"] == "0"]
    rescued = sum(int(r["split_refit"]) for r in selected_wrong)
    plus, minus = changes("twelve_refit", "split_refit")
    check_tokens(claims, "C04", f"any correct {total('split_oracle'):,}",
                 f"(+{plus}/-{minus})", f"(+{100 * (gained - lost_split) / n:.2f} pp)",
                 f"{rescued} of {len(selected_wrong)} selection failures rescued",
                 f"{gained - rescued} rescues without a correct finalist")
    for token in (f"{total('split_ranked'):,}", f"{total('twelve_ranked'):,}",
                  f"{total('split_refit'):,}", f"{total('twelve_refit'):,}",
                  f"+{gained}/-{lost_split}"):
        require("C04", values["C04"], token)

    capped = sum(int(r["fitted"]) == 256 for r in rows)
    draws = statistics.median(int(r["raw"]) for r in rows)
    if any(not 0 < int(r["valid"]) <= int(r["fitted"]) <= 256
           or int(r["raw"]) > 32768 or int(r["unscreened_fits"]) != 256 for r in rows):
        fail("C21: invalid fixed-cap workload")
    check_tokens(claims, "C21", f"{capped:,} of {n:,} reached 256 fits",
                 f"{total('fitted'):,} attempts, {total('valid'):,} valid, median {draws:,.1f} draws",
                 f"{screened - total('three_oracle')} vs {screened - total('twelve_oracle')} trials")


def check_timed(claims):
    (first, replay), pools = checked_passes(REVIEW_FOLDERS)
    scenes = sorted({key[0] for key in pools})
    small = sum(width < 768 for width, _ in pools.values())
    check_tokens(claims, "C20", f"{len(scenes)} reused scenes, {len(pools):,} pairs, {small} below 768 queries",
                 "up to 5,000 targets", f"seeds 42/43/44, 2 passes, {2 * len(first['mutual']):,} calls per method",
                 "0.10 m residual, 15 deg / 0.30 m pose, 2.9 ms verification")
    for folder in (*REVIEW_FOLDERS, *NATIVE_FOLDERS):
        settings = json.loads((folder / "report.json").read_text(encoding="utf-8"))["settings"]
        if (settings["numpy"], settings["torch"], settings["gpu"], settings["pause_gc"]) != (
                "2.5.5", "2.10.0+cu130", "NVIDIA GeForce RTX 4060 Laptop GPU", True):
            fail(f"C20: unexpected recorded software or hardware in {folder}")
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

    records = check_time_table(REVIEW_FOLDERS, dict(zip(method_order, (
        "Mutual RANSAC", "Fast geometric filter", "Certificate refit", "Native filter",
        "Native single winner", "Native three finalists", "Native split shortlist + refit"))))
    rows_all = records[split]
    latency_ratio = statistics.median(t[1] for t in split_values) / statistics.median(
        t[1] for t in mutual_values)
    correct = sum(r["pose_success"] == "True" for r in records["certificate_refit"])
    check_tokens(claims, "C22", f"system passes {pass_rates(first, replay, split)}",
                 f"down {100 * (1 - latency_ratio):.1f}% vs mutual",
                 f"Python refit {correct:,} correct, {correct - rows[2][1]} late")
    late, = [r for r in rows_all if float(r["verify_ms"]) > DEADLINE_MS]
    if (late["scene"], late["seed"], late["pose_success"]) != ("sun3d-hotel_uc-scan3", "42", "False"):
        fail("C22: unexpected late split trial")
    check_tokens(claims, "C22", f"Hotel UC {late['source']}→{late['target']}, "
                 f"search {float(late['search_ms']):.3f} ms, refit stage {float(late['refit_ms']):.3f} ms, "
                 f"total {float(late['verify_ms']):.3f} ms")
    for scene, source, target, label in (
            ("sun3d-hotel_umd-maryland_hotel1", "42", "55", "Hotel UMD 1"),
            ("sun3d-mit_76_studyroom-76-1studyroom2", "8", "34", "MIT study")):
        examples = []
        for method in ("mutual", split):
            row, = [r for r in records[method][:len(first[method])]
                    if (r["scene"], r["source"], r["target"], r["seed"]) == (scene, source, target, "42")]
            examples.append(f"{float(row['rotation_error_deg']):.2f}° / "
                            f"{float(row['translation_error_m']):.3f} m ({row['fit_inliers']})")
        check_tokens(claims, "C23", f"{label} {source}→{target}: " + ", ".join(examples))

    def threshold(rotation, translation, data=rows_all):
        count = sum(
            bool(row["rotation_error_deg"]) and float(row["rotation_error_deg"]) <= rotation
            and float(row["translation_error_m"]) <= translation
            and float(row["verify_ms"]) <= DEADLINE_MS for row in data)
        return count, 100 * count / len(data)

    thresholds = [(5, 0.10), (10, 0.20), (15, 0.30)]
    evidence = EVIDENCE_PATH.read_text(encoding="utf-8")
    for method, label in (("mutual", "Mutual RANSAC"), ("fast_filter", "Python filter"),
                          ("native_stream_768", "Native single winner"),
                          ("native_alternate4", "Native three finalists"), (split, "Native split + refit")):
        rates = [threshold(a, t, records[method])[1] for a, t in thresholds]
        require("C10", evidence, f"| {label} | " + " | ".join(f"{rate:.2f}%" for rate in rates) + " |")
    joint = [threshold(a, t) for a, t in thresholds]
    value = claims["C10"][1]
    if " / ".join(f"{rate:.2f}%" for _, rate in joint) not in value:
        fail("C10: threshold sweep changed")
    for label, (count, rate) in (("translation", threshold(15, 0.10)), ("rotation", threshold(5, 0.30))):
        require("C10", value, f"{label} alone {count:,} ({rate:.2f}%)")
    return pools


def pass_rates(first, replay, method):
    return " / ".join(f"{100 * sum(r[0] for r in p[method].values()) / len(p[method]):.2f}%"
                      for p in (first, replay))


def check_native(claims, pools):
    (first, replay), native_pools = checked_passes(NATIVE_FOLDERS, methods=NATIVE_METHODS)
    if pools != native_pools:
        fail("C20: native and system trial inputs differ")
    check_time_table(NATIVE_FOLDERS, dict(zip(NATIVE_POLICIES, (
        "Off | 12 forward", "On | 3 forward", "On | 12 forward", "On | 6 forward + 6 alternate"))), native=True)
    off, _, forward, split = NATIVE_POLICIES
    check_tokens(claims, "C22", f"matched passes {pass_rates(first, replay, split)}")
    if any(sum(p[split][key][0] - p[forward][key][0] for key in p[split]) >= 0 for p in (first, replay)):
        fail("C09: split did not trail twelve forward slots in both passes")
    # Keep all seeds and passes of a scene together in the deletion check.
    differences = defaultdict(list)
    for p in (first, replay):
        for key, trial in p[off].items():
            differences[key[0]].append(p[forward][key][0] - trial[0])
    by_scene = [100 * statistics.mean(values) for values in differences.values()]
    omitted = [100 * statistics.mean(d for scene, values in differences.items()
                                     if scene != skip for d in values) for skip in differences]
    if min(by_scene) <= 0:
        fail("C09: screening did not improve every scene")
    check_tokens(claims, "C09", f"scene gains {min(by_scene):.2f}-{max(by_scene):.2f} pp",
                 f"leave-one-scene-out {min(omitted):.2f}-{max(omitted):.2f} pp")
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


def check_fragment(claims, pools):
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
    if report["settings"]["trials"] != 512 or report["settings"]["queries"] != 256:
        fail("C12: fragment query or draw cap changed")
    groups = {"3DMatch": defaultdict(list), "3DLoMatch": defaultdict(list)}
    for row in rows:
        key = row["scene"], int(row["source"]), int(row["target"])
        groups[row["benchmark"]][key].append(row)
        good = (bool(row["rotation_error_deg"]) and float(row["rotation_error_deg"]) <= 15
                and float(row["translation_error_m"]) <= 0.30)
        if row["pose_success"] != str(good):
            fail(f"C12: inconsistent fragment pose error at {key}")
    for group in groups.values():
        for candidates in group.values():
            if [r["candidate"] for r in candidates] != ["fcgf", "centered_fcgf", "unique_fcgf"]:
                fail("C12: unexpected candidate set or tie-breaking order")
    full, low = groups["3DMatch"].keys(), groups["3DLoMatch"].keys()
    if low != pools.keys():
        fail("C20: fragment and timing pair sets differ")
    check_tokens(claims, "C20", f"{len(full):,} + {len(low):,} entries, "
                 f"{len(full & low)} shared, {len(full | low):,} distinct")
    selector = report["summary"]["3DLoMatch"]["selectors"]
    maps = groups["3DLoMatch"].values()
    best = sum(min(group, key=lambda r: int(r["clique_bound"]))["pose_success"] == "True"
               for group in maps) / len(low)
    raw = sum(group[0]["pose_success"] == "True" for group in maps) / len(low)
    if (best != selector["clique_selector"]["pose_success_rate"]
            or raw != selector["fixed_fcgf"]["pose_success_rate"]):
        fail("C12: selector summary disagrees with candidates")
    best, raw = 100 * best, 100 * raw
    value = claims["C12"][1]
    if f"{best:.2f}%" != "28.90%" or f"{raw:.2f}%" != "29.38%":
        fail(f"C12: selector values changed: {best:.2f}, {raw:.2f}")
    for token in (f"{best:.2f}%", f"{raw:.2f}%"):
        require("C12", value, token)

    failure = json.loads((ROOT / "results/failure_audit_heldout/report.json").read_text(encoding="utf-8"))
    counts = failure["counts"]
    with (ROOT / "results/failure_audit_heldout/trials.csv").open(encoding="utf-8", newline="") as stream:
        trials = list(csv.DictReader(stream))
    if Counter(r["outcome"] for r in trials) != counts or len(trials) != failure["trials"]:
        fail("C13: failure audit summary disagrees with trial-level counts")
    check_tokens(claims, "C13", f"{len(trials):,} trials, {counts['success']:,} successes")
    prefixes = {}
    for number, suffix in enumerate(("", "_replay"), start=1):
        path = ROOT / "results" / ("hypothesis_ranking_heldout" + suffix) / "pairs.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["method"] == "native_soft_rank":
                    key = r["scene"], r["source"], r["target"], r["seed"], str(number)
                    success = r["pose_success"] == "True" and float(r["verify_ms"]) <= DEADLINE_MS
                    prefixes[key] = r["scored_hypotheses"], success
    for r in trials:
        key = r["scene"], r["source"], r["target"], r["seed"], r["pass"]
        if prefixes.pop(key, None) != (r["scored"], r["outcome"] == "success"):
            fail(f"C13: replay disagrees with original timing log for {key}")
        if r["outcome"] == "success":
            continue
        if int(r["correct_candidates_in_prefix"]):
            expected = "correct_candidate_discarded"
        elif int(r["correct_candidates_in_full_stream"]):
            expected = "correct_candidate_later"
        else:
            expected = "reference_top1_refit_" + ("works" if r["reference_top1_refit_works"] == "True" else "fails")
        if r["outcome"] != expected:
            fail("C13: inconsistent failure classification")
    if prefixes:
        fail("C13: replay missing trials")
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


def check_external(claims, pools):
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

    passes = [load_folder(folder) for folder in CALIBRATION_FOLDERS]
    for records in passes:
        dev = {(r["scene"], r["source"], r["target"]) for r in records}
        if {scene for scene, _, _ in dev} != {"7-scenes-redkitchen"} or len(dev) != 525:
            fail("C20: unexpected calibration pairs")
        check_tokens(claims, "C20", f"{len(dev)} RedKitchen development pairs")
    tables = [pooled([records]) for records in passes]
    single = [recommendation(table) for table in tables]
    combined = recommendation(pooled(passes))
    check_tokens(claims, "C14", "24 threads maximum")
    for folder in (*CALIBRATION_FOLDERS, *EXTERNAL_FOLDERS):
        settings = json.loads((folder / "report.json").read_text(encoding="utf-8"))["settings"]
        if (settings["open3d_version"], settings["open3d_threads"], settings["edge_similarity"]) != (
                "0.20.0", 24, 0.9):
            fail(f"C14: unexpected Open3D settings in {folder}")
        if folder in EXTERNAL_FOLDERS and settings["iterations"] != combined:
            fail(f"C15: {folder} did not use pooled recommendations")
    for data in (first, replay):
        for key, row in data["mutual"].items():
            width, mutual = pools[key[:3]]
            if row[3] != width or any(data[m][key][3] != mutual for m in ("open3d_ransac_pool_edge", "open3d_fgr")):
                fail(f"C14: input widths differ at {key}")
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
    for folder in UNSEEN_FOLDERS:
        settings = json.loads((folder / "report.json").read_text(encoding="utf-8"))["settings"]
        if (settings["overlap_radius"] != 0.03 or settings["rows"] != len(pairs) * 3 * 3
                or settings["max_fragments"] != 32 or settings["overlap_range"] != [0.1, 0.3]):
            fail(f"C16: unexpected transfer protocol or row count in {folder}")
    scene_count = len({key[0] for key in pairs})
    check_tokens(claims, "C16", f"{len(pairs)} pairs, {scene_count} scenes, 3 cm directed overlap radius")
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
    declared, issues = scan_sources()
    if issues or declared != set(THEOREMS) or len(declared) != 25:
        fail(f"C17: Lean manifest changed or source scan failed: {issues}, {declared ^ set(THEOREMS)}")
    check_tokens(claims, "C17", f"{len(declared)} theorems", "LEAN OK")


def check_blender_room(claims):
    folder = ROOT / "results/blender_room"
    report = json.loads((folder / "registration_report.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "scene_meta.json").read_text(encoding="utf-8"))
    projection = json.loads((folder / "projection.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (settings["queries"] != 768 or settings["voxel"] != 0.04
            or settings["normal_radius"] != 0.10 or settings["fpfh_radius"] != 0.20
            or settings["budget_ms"] != 1000 or report["matching"]["queries"] != 768
            or settings["epsilon"] != 0.08 or settings["seed"] != 42):
        fail("C19: Blender-room protocol settings changed")
    if (meta["width"], meta["height"], meta["blender_engine"], meta["samples"]) != (2400, 1800, "CYCLES", 256):
        fail("C19: render settings changed")
    if report["width"] != 2400 or report["height"] != 1800:
        fail("C19: Blender-room render resolution changed")
    if report["raw_cloud_points"] != {"a": 13026, "b": 13098}:
        fail("C19: Blender-room cloud sizes changed")
    reference = report["reference_pose"]
    R_ref, t_ref = reference["R"], reference["t"]
    a, b = meta["camera_a"], meta["camera_b"]
    if meta["sampling_K"] != a["K"] or meta["reference_pose"] != reference:
        fail("C19: sampling camera or reference changed")
    for camera, lens in ((a, 29.5), (b, 31.0)):
        focal = meta["width"] * lens / 36
        if camera["K"] != [[focal, 0, 1200], [0, focal, 900], [0, 0, 1]]:
            fail("C19: render projection disagrees with lens")
    # Relative camera transform B^T A, B^T (origin_A - origin_B).
    for i in range(3):
        axis = [row[i] for row in b["R_wc"]]
        if abs(sum(axis[k] * (a["location"][k] - b["location"][k]) for k in range(3)) - t_ref[i]) > 1e-10:
            fail("C19: inconsistent reference translation")
        for j in range(3):
            if abs(sum(axis[k] * a["R_wc"][k][j] for k in range(3)) - R_ref[i][j]) > 1e-10:
                fail("C19: inconsistent reference rotation")
    matching = report["matching"]
    check_tokens(claims, "C19", "2400 × 1800, 256 samples", "13,026 / 13,098 raw points", "1 s budget",
                 f"{matching['mutual']} mutual, {matching['mutual_residual_le_epsilon']} consistent",
                 f"{matching['top1_residual_le_epsilon']} top-1 / {matching['top4_contains_reference_le_epsilon']} top-4",
                 f"overlays {projection['overlay_reference']:,} / {projection['overlay_estimate']:,}",
                 f"{projection['chosen']} shown, {projection['amber']} amber")
    consistent = projection["reference_consistent_inliers"]
    support = report["methods"]["native_shortlist_refit_large"]["inliers"]
    if not projection["chosen"] - projection["amber"] <= consistent <= min(
            support, matching["top1_residual_le_epsilon"]):
        fail("C19: inconsistent count of reference inliers")
    check_tokens(claims, "C19", f"{consistent} of {support} split inliers consistent at reference")
    chosen = set(projection["query_indices"])
    if len(chosen) != projection["chosen"] or not chosen.issubset(
            report["methods"]["native_shortlist_refit_large"]["inlier_query_indices"]):
        fail("C19: illustrated queries must be distinct forward inliers")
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
        if (angle > 15 or distance > 0.30 or entry["elapsed_ms"] > settings["budget_ms"]
                or entry["inliers"] != len(set(entry["inlier_query_indices"]))):
            fail(f"C19: {method} inconsistent inliers or thresholds")
        errors[method] = (angle, distance, entry["inliers"])
    native = errors["native_shortlist_refit_large"]
    mutual = errors["mutual"]
    value = claims["C19"][1]
    for token in (f"{native[0]:.2f}° / {native[1]:.4f} m",
                  f"{mutual[0]:.2f}° / {mutual[1]:.4f} m",
                  f"{native[2]} vs {mutual[2]} inliers", "both pass",
                  "768 queries", "0.08 m tolerance"):
        require("C19", value, token)
    for name in ("registration_board.png", "matches_board.png", "view_a.png", "view_b.png",
                 "overlay_reference_b.png", "overlay_estimate_b.png", "matches_clean.png"):
        if not (folder / name).is_file():
            fail(f"C19: missing Blender-room output {name}")


def check_history(claims):
    for study in ("paired_768", "shortlist_refit_followup_heldout"):
        reports = [json.loads((ROOT / "results" / (study + suffix) / "report.json").read_text(
            encoding="utf-8"))["summary"] for suffix in ("", "_replay")]
        for method in ("native_shortlist_refit_large", "mutual"):
            rows = [report[method] for report in reports]
            rate = 100 * sum(r["on_time_successes"] for r in rows) / sum(r["runs"] for r in rows)
            if method == "mutual":
                if study == "paired_768":
                    check_tokens(claims, "C24", f"vs {rate:.2f}% mutual")
                continue
            late = sum(r["deadline_misses"] for r in rows if r["max_verify_ms"] > DEADLINE_MS)
            check_tokens(claims, "C24", f"{rate:.2f}% split ({late} late)")


def check_blind_eth(claims):
    report = json.loads((ROOT / "results/blind_eth/report.json").read_text(encoding="utf-8"))
    scenes = report["pairs_by_scene"]
    if sum(scenes.values()) != report["test_pairs"]:
        fail("C25: ETH pair count differs from per-sequence totals")
    trials = report["test_pairs"] * len(report["seeds"])
    pooled_rows = [row for row in report["groups"] if row["scene"] == "all"]
    if sum(row["trials"] for row in pooled_rows) != report["trial_count"]:
        fail("C25: pooled ETH trial count is inconsistent")
    methods = ("shomei", "shomei_forward", "open3d_ransac", "open3d_ransac_all", "open3d_fgr", "sc2_pcr")
    check_tokens(claims, "C25", f'{report["test_pairs"]:,} pairs', f"{len(scenes)} sequences",
                 f"{trials:,} trials per row")
    for budget in ("2.9", "10", "30"):
        by_method = {row["method"]: row for row in pooled_rows if row["budget_ms"] == budget}
        counts = " / ".join(f'{by_method[method]["on_time_correct"]:,}' for method in methods)
        check_tokens(claims, "C25", f"{budget} ms: {counts}")


def check_blind_fcgf(claims):
    report = json.loads((ROOT / "results/blind_fcgf/report.json").read_text(encoding="utf-8"))
    totals = {(r["budget_ms"], r["method"]): r for r in report["groups"] if r["scene"] == "all"}
    pair_count = report["test_pairs"]
    sequences = len(report["pairs_by_scene"])
    trials_per_entry = pair_count * len(report["seeds"])
    if (sum(report["pairs_by_scene"].values()) != pair_count
            or any(r["trials"] != trials_per_entry for r in totals.values())
            or len(totals) * trials_per_entry != report["trial_count"]):
        fail("C26: inconsistent FCGF trial coverage")
    check_tokens(claims, "C26", f"{pair_count} pairs", f"{sequences} sequences", f"{trials_per_entry} trials per row")
    three = []
    for budget in ("2.9", "10", "30"):
        screen, unscreen = (totals[budget, method]["on_time_correct"]
                            for method in ("shomei_screened", "shomei_unscreened"))
        paired, = (r for r in report["matched_native"][budget] if r["right"] == "shomei_unscreened")
        gained, lost = paired["left_only"], paired["right_only"]
        if gained - lost != screen - unscreen:
            fail(f"C26: paired screening changes differ from the totals at {budget} ms")
        check_tokens(claims, "C26", f"{budget} ms: {screen} / {unscreen} (+{gained}/-{lost})")
        three.append(str(totals[budget, "shomei_three"]["on_time_correct"]))
    check_tokens(claims, "C26", "three slots: " + " / ".join(three))


def check_blind_fcgf_fixedcap(claims):
    folder = ROOT / "results/blind_fcgf_fixedcap"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "score_manifest.json").read_text(encoding="utf-8"))
    for filename, protocol_key in (("predictions.csv.gz", "predictions_sha256"),
                                   ("candidate_poses.npz", "candidates_sha256"),
                                   ("finalist_poses.npz", "finalists_sha256"),
                                   ("candidate_index.csv", "candidate_index_sha256"),
                                   ("finalist_index.csv", "finalist_index_sha256")):
        if digest(folder / filename) != protocol[protocol_key]:
            fail(f"C27: frozen prediction artifact changed: {filename}")
    for filename, manifest_key in (("predictions.csv.gz", "predictions_sha256"),
                                   ("candidate_poses.npz", "candidate_poses_sha256"),
                                   ("finalist_poses.npz", "finalist_poses_sha256"),
                                   ("scored_predictions.csv.gz", "scored_predictions_sha256"),
                                   ("correspondence_support.csv", "correspondence_support_sha256"),
                                   ("report.json", "report_sha256")):
        if digest(folder / filename) != manifest[manifest_key]:
            fail(f"C27: scored artifact changed: {filename}")
    if (protocol["pairs"], protocol["seeds"], protocol["fit_cap"], protocol["raw_prefix_triplets"]) != (
            299, [42, 43, 44], 256, 256):
        fail("C27: fixed-cap protocol changed")
    if report["pairs"] != 299 or report["trials_per_policy"] != 897 or report["total_policy_rows"] != 3588:
        fail("C27: fixed-cap trial coverage changed")
    with gzip.open(folder / "scored_predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    key_fields = ("scene", "source", "target", "seed", "policy")
    keys = [tuple(row[name] for name in key_fields) for row in rows]
    if len(rows) != 3588 or len(set(keys)) != len(rows):
        fail("C27: duplicate or missing pair-seed-policy rows")
    stages = ("fitcap_generated_correct", "rawprefix_generated_correct", "retained_correct",
              "forward_correct", "ranked_correct", "refit_correct")
    policies = ("screened12", "unscreened12", "screened3", "screened_split")
    computed = {}
    for policy in policies:
        subset = [r for r in rows if r["policy"] == policy]
        if len(subset) != 897:
            fail(f"C27: wrong trial count for {policy}")
        for stage in stages:
            computed[policy, stage, "all"] = sum(r[stage] == "True" for r in subset)
            for scene in ("cables_3", "mannequin_1", "sfm_bench", "sfm_lab_room_1"):
                computed[policy, stage, scene] = sum(r[stage] == "True" for r in subset if r["scene"] == scene)
                stored = next(g["successes"] for g in report["groups"]
                              if g["policy"] == policy and g["stage"] == stage and g["scene"] == scene)
                if stored != computed[policy, stage, scene]:
                    fail(f"C27: per-scene summary disagrees for {policy}/{stage}/{scene}")
            stored = next(g["successes"] for g in report["groups"]
                          if g["policy"] == policy and g["stage"] == stage and g["scene"] == "all")
            if stored != computed[policy, stage, "all"]:
                fail(f"C27: pooled summary disagrees for {policy}/{stage}")

    screened, unscreened = "screened12", "unscreened12"
    for stage in stages:
        left = {(r["scene"], r["source"], r["target"], r["seed"]): r[stage] == "True"
                for r in rows if r["policy"] == screened}
        right = {(r["scene"], r["source"], r["target"], r["seed"]): r[stage] == "True"
                 for r in rows if r["policy"] == unscreened}
        gain = sum(value and not right[key] for key, value in left.items())
        loss = sum(value and not left[key] for key, value in right.items())
        stored = report["paired"][stage]["screened12_vs_unscreened12"]
        if (gain, loss, gain - loss) != (stored["left_only"], stored["right_only"], stored["net"]):
            fail(f"C27: paired summary disagrees for {stage}")
    generation = (computed[screened, "fitcap_generated_correct", "all"],
                  computed[unscreened, "fitcap_generated_correct", "all"])
    retained = (computed[screened, "retained_correct", "all"],
                computed[unscreened, "retained_correct", "all"])
    refit = (computed[screened, "refit_correct", "all"],
             computed[unscreened, "refit_correct", "all"])
    check_tokens(claims, "C27", "299 pairs", "897 trials per policy",
                 f"correct generated {generation[0]} vs {generation[1]}",
                 f"correct retained {retained[0]} vs {retained[1]}",
                 f"after refit {refit[0]} vs {refit[1]}",
                 f"three screened {computed['screened3', 'refit_correct', 'all']}",
                 f"split screened {computed['screened_split', 'refit_correct', 'all']}")

    raw_work = report["raw_prefix_work"]
    raw_screen, raw_unscreen = (raw_work["rawprefix_screened"], raw_work["rawprefix_unscreened"])
    if (raw_screen["trials"], raw_unscreen["trials"]) != (897, 897):
        fail("C28: raw-prefix trial count changed")
    support = report["correspondence_support"]
    cable = support["cables_3"]
    cable_generated = (computed[screened, "fitcap_generated_correct", "cables_3"],
                       computed[unscreened, "fitcap_generated_correct", "cables_3"])
    if (cable["queries"], cable["top1_inliers"], cable["mutual_matches"], cable["mutual_inliers"],
            cable["pairs_with_zero_mutual_inliers"]) != (29841, 378, 1320, 20, 33):
        fail("C28: cable correspondence support changed")
    if cable_generated != (1, 5) or computed[screened, "refit_correct", "cables_3"] != 0 \
            or computed[unscreened, "refit_correct", "cables_3"] != 0:
        fail("C28: cable fixed-cap outcomes changed")
    check_tokens(claims, "C28", f"{raw_screen['accepted_fit_attempts']:,} screened",
                 f"{raw_unscreen['accepted_fit_attempts']:,} unscreened",
                 f"correct generated {computed[screened, 'rawprefix_generated_correct', 'all']} vs "
                 f"{computed[unscreened, 'rawprefix_generated_correct', 'all']}",
                 "378/29,841", "20/1,320", "33/42", "1/126 vs 5/126")

    bench = "sfm_bench"
    bench_generated = (computed[screened, "fitcap_generated_correct", bench],
                       computed[unscreened, "fitcap_generated_correct", bench])
    bench_retained = (computed[screened, "retained_correct", bench],
                      computed[unscreened, "retained_correct", bench])
    bench_refit = (computed[screened, "refit_correct", bench],
                   computed[unscreened, "refit_correct", bench])
    timed = report["timed_screening_diagnostics"]["by_budget_ms"]
    changes = [(timed[budget]["by_scene"][bench]["screened_only"],
                timed[budget]["by_scene"][bench]["unscreened_only"]) for budget in ("2.9", "10", "30")]
    support_wins = report["timed_screening_diagnostics"]["sfm_bench_2_9ms_support_by_outcome"]
    check_tokens(claims, "C29", f"correct generated {bench_generated[0]} vs {bench_generated[1]}",
                 f"retained {bench_retained[0]} vs {bench_retained[1]}",
                 f"after refit {bench_refit[0]} vs {bench_refit[1]}",
                 "2.9 ms 12/18", "10 ms 6/13", "30 ms 8/6",
                 f"top-1 support {support_wins['screened_only']['mean_top1_inliers']:.1f} vs "
                 f"{support_wins['unscreened_only']['mean_top1_inliers']:.1f}",
                 f"mutual inlier rate {100*support_wins['screened_only']['mean_mutual_inlier_rate']:.2f}% vs "
                 f"{100*support_wins['unscreened_only']['mean_mutual_inlier_rate']:.2f}%")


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
    pools = check_timed(claims)
    check_native(claims, pools)
    check_fragment(claims, pools)
    check_external(claims, pools)
    check_history(claims)
    check_unseen(claims)
    check_blind_eth(claims)
    check_blind_fcgf(claims)
    check_blind_fcgf_fixedcap(claims)
    check_lean(claims)
    check_blender_room(claims)
    print(f"{len(claims)} claims, {len(sections)} evidence sections, links and values checked")


if __name__ == "__main__":
    main()
