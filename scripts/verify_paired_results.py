"""Check the published 768-query benchmark using only the standard library."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


METHODS = {
    "mutual": "Mutual RANSAC",
    "native_stream_768": "Single winner",
    "native_alternate4": "Three finalists",
    "native_shortlist_refit_large": "Split shortlist",
}
DEADLINE_MS = 2.9


def check_pass(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (not settings["shared_queries"] or settings["budget_ms"] != DEADLINE_MS
            or settings["split"] != "heldout" or settings["queries"] != 768
            or settings["epsilon_m"] != 0.10 or settings["feature_seed"] != 42):
        raise ValueError(f"{folder}: unexpected benchmark settings")
    data = {method: {} for method in METHODS}
    pools = {}
    with (folder / "pairs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in data:
                continue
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
    if (len(keys) != 3768 or len({k[0] for k in keys}) != 7 or len({k[:3] for k in keys}) != 1256
            or {k[3] for k in keys} != {42, 43, 44}):
        raise ValueError(f"{folder}: incomplete pair or seed coverage")
    for method, trials in data.items():
        saved = report["summary"][method]
        if (trials.keys() != keys or saved["runs"] != len(keys)
                or saved["on_time_successes"] != sum(v[0] for v in trials.values())
                or saved["deadline_misses"] != sum(v[1] > DEADLINE_MS for v in trials.values())
                or saved["max_verify_ms"] != max(v[1] for v in trials.values())
                or saved["median_verify_ms"] != median(v[1] for v in trials.values())):
            raise ValueError(f"{folder}: inconsistent report for {method}")
    return data, pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path,
                        default=[Path("results/paired_768"), Path("results/paired_768_replay")])
    args = parser.parse_args()
    if len(args.folders) != 2 or args.folders[0].resolve() == args.folders[1].resolve():
        parser.error("Provide two distinct timing passes")
    (first, first_pools), (replay, replay_pools) = map(check_pass, args.folders)
    if first["mutual"].keys() != replay["mutual"].keys() or first_pools != replay_pools:
        raise ValueError("Timing passes cover different trials")
    print(f"{len(first_pools)} pairs, {sum(width < 768 for width, _ in first_pools.values())} below 768 queries")
    print("Method               On time       Rate   Late   Median ms   Max ms   Match + verify ms")
    for method, label in METHODS.items():
        rows = [*first[method].values(), *replay[method].values()]
        successful, elapsed, matching = zip(*rows)
        combined = median(t + m for t, m in zip(elapsed, matching))
        late = sum(t > DEADLINE_MS for t in elapsed)
        print(f"{label:18} {sum(successful):4}/{len(rows)}   {sum(successful)/len(rows):7.2%}"
              f"   {late:4}   {median(elapsed):9.3f}   {max(elapsed):6.3f}   {combined:17.3f}")


if __name__ == "__main__":
    main()
