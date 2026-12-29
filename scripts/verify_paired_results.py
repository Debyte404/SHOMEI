"""Check the published 768-query benchmark using only the standard library."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median


METHODS = {
    "mutual": "Mutual RANSAC",
    "fast_filter": "Fast filter",
    "certificate_refit": "Certificate refit",
    "native_filter": "Native filter",
    "native_stream_768": "Single winner",
    "native_alternate4": "Three finalists",
    "native_shortlist_refit_large": "Split shortlist",
}
DEADLINE_MS = 2.9
DEFAULT_FOLDERS = (Path("results/review_768"), Path("results/review_768_replay"))
SCENE_PAIRS = {
    "sun3d-home_at-home_at_scan1_2013_jan_1": 289,
    "sun3d-home_md-home_md_scan9_2012_sep_30": 230,
    "sun3d-hotel_uc-scan3": 218,
    "sun3d-hotel_umd-maryland_hotel1": 158,
    "sun3d-hotel_umd-maryland_hotel3": 49,
    "sun3d-mit_76_studyroom-76-1studyroom2": 240,
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika": 72,
}


def check_pass(folder, methods=METHODS):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (settings["shared_queries"] is not True or settings["budget_ms"] != DEADLINE_MS
            or settings["split"] != "heldout" or settings["queries"] != 768
            or settings["targets"] != 5000 or settings["seeds"] != [42, 43, 44]
            or settings["reserve_ms"] != 0.65 or settings["tail_margin_ms"] != 1.75
            or report["pair_count"] != 1256 or set(report["summary"]) != set(methods)
            or settings["epsilon_m"] != 0.10 or settings["feature_seed"] != 42):
        raise ValueError(f"{folder}: unexpected benchmark settings")
    data = {method: {} for method in methods}
    pools = {}
    path = folder / "pairs.csv"
    stream = (path.open(encoding="utf-8", newline="") if path.exists()
              else gzip.open(folder / "pairs.csv.gz", "rt", encoding="utf-8", newline=""))
    with stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in data:
                raise ValueError(f"{folder}: unexpected method {method}")
            key = row["scene"], int(row["source"]), int(row["target"]), int(row["seed"])
            width = int(row["queries"])
            if key in data[method] or not 3 <= width <= 768:
                raise ValueError(f"{method} {key}: duplicate trial or incorrect query count")
            sizes = width, int(row["seed_pool"])
            if pools.setdefault(key[:3], sizes) != sizes or not 0 <= sizes[1] <= width:
                raise ValueError(f"{key}: mismatched query or mutual pool sizes")
            angle, distance = row["rotation_error_deg"], row["translation_error_m"]
            if bool(angle) != bool(distance):
                raise ValueError(f"{method} {key}: incomplete pose errors")
            if angle and any(not math.isfinite(float(v)) or float(v) < 0 for v in (angle, distance)):
                raise ValueError(f"{method} {key}: invalid pose errors")
            correct = bool(angle) and float(angle) <= 15 and float(distance) <= 0.30
            if str(correct) != row["pose_success"]:
                raise ValueError(f"{method} {key}: inconsistent pose label")
            elapsed = float(row["verify_ms"])
            matching = float(row["match_ms"])
            if not all(math.isfinite(v) and v >= 0 for v in (elapsed, matching)):
                raise ValueError(f"{method} {key}: invalid timing")
            data[method][key] = correct and elapsed <= DEADLINE_MS, elapsed, matching

    keys = data["mutual"].keys()
    counts = {scene: sum(pair[0] == scene for pair in pools) for scene in SCENE_PAIRS}
    if (len(keys) != 3768 or len(pools) != 1256 or counts != SCENE_PAIRS
            or {k[3] for k in keys} != {42, 43, 44}):
        raise ValueError(f"{folder}: incomplete pair or seed coverage")
    for method, trials in data.items():
        saved = report["summary"][method]
        if trials.keys() != keys:
            raise ValueError(f"{folder}: incomplete trial coverage for {method}")
        successes = sum(v[0] for v in trials.values())
        gained, lost = paired_changes(data, method)
        if (saved["runs"] != len(keys)
                or saved["on_time_successes"] != successes
                or saved["on_time_success_rate"] != successes / len(keys)
                or saved["on_time_gained_vs_mutual"] != gained
                or saved["on_time_lost_vs_mutual"] != lost
                or saved["deadline_misses"] != sum(v[1] > DEADLINE_MS for v in trials.values())
                or saved["median_match_and_verify_ms"] != median(v[1] + v[2] for v in trials.values())
                or saved["max_verify_ms"] != max(v[1] for v in trials.values())
                or saved["median_verify_ms"] != median(v[1] for v in trials.values())):
            raise ValueError(f"{folder}: inconsistent report for {method}")
    return data, pools


def paired_changes(data, method):
    baseline = data["mutual"]
    gained = sum(row[0] and not baseline[key][0] for key, row in data[method].items())
    lost = sum(not row[0] and baseline[key][0] for key, row in data[method].items())
    return gained, lost


def checked_passes(folders, methods=METHODS):
    if len(folders) != 2 or folders[0].resolve() == folders[1].resolve():
        raise ValueError("Provide two distinct timing passes")
    (first, first_pools), (replay, replay_pools) = [check_pass(folder, methods) for folder in folders]
    if first["mutual"].keys() != replay["mutual"].keys() or first_pools != replay_pools:
        raise ValueError("Timing passes cover different trials")
    if first == replay:
        raise ValueError("Both passes contain identical timings")
    return (first, replay), first_pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, default=DEFAULT_FOLDERS)
    args = parser.parse_args()
    (first, replay), first_pools = checked_passes(args.folders)
    print(f"{len(first_pools)} pairs, {sum(width < 768 for width, _ in first_pools.values())} below 768 queries")
    print("Method               On time       Rate   Late   Median ms   Max ms   Match + verify ms   Gained   Lost")
    for method, label in METHODS.items():
        rows = [*first[method].values(), *replay[method].values()]
        successful, elapsed, matching = zip(*rows)
        combined = median(t + m for t, m in zip(elapsed, matching))
        late = sum(t > DEADLINE_MS for t in elapsed)
        gained, lost = map(sum, zip(paired_changes(first, method), paired_changes(replay, method)))
        print(f"{label:18} {sum(successful):4}/{len(rows)}   {sum(successful)/len(rows):7.2%}"
              f"   {late:4}   {median(elapsed):9.3f}   {max(elapsed):6.3f}   {combined:17.3f}"
              f"   {gained:6}   {lost:4}")


if __name__ == "__main__":
    main()
