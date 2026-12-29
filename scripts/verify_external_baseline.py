"""Check the Open3D external-baseline passes using only the standard library."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

METHODS = ("mutual", "fast_filter", "certificate_refit", "native_filter",
           "native_shortlist_refit_unscreened", "native_shortlist_refit_three",
           "native_shortlist_refit_forward", "native_shortlist_refit_large",
           "open3d_ransac", "open3d_ransac_edge", "open3d_ransac_pool_edge", "open3d_fgr")
FINAL_METHODS = ("mutual", "native_shortlist_refit_large", "open3d_ransac", "open3d_ransac_edge",
                 "open3d_ransac_pool_edge", "open3d_fgr")
DEADLINE_MS = 2.9
DEFAULT_FOLDERS = (Path("results/open3d_baseline"), Path("results/open3d_baseline_replay"))


def _rows(folder):
    path = folder / "pairs.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)
    else:
        with gzip.open(folder / "pairs.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def check_pass(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (settings["split"] != "heldout" or settings["budget_ms"] != DEADLINE_MS
            or settings["queries"] != 768 or settings["targets"] != 5000
            or settings["epsilon_m"] != 0.10 or settings["feature_seed"] != 42
            or settings["seeds"] != [42, 43, 44] or settings["shared_queries"] is not True
            or report["pair_count"] != 1256 or set(report["summary"]) != set(FINAL_METHODS)):
        raise ValueError(f"{folder}: unexpected benchmark settings")
    if settings.get("iterations") is None or settings["open3d_version"] is None:
        raise ValueError(f"{folder}: missing baseline calibration settings")
    data = {method: {} for method in FINAL_METHODS}
    pools = {}
    for row in _rows(folder):
        method = row["method"]
        if method not in data:
            raise ValueError(f"{folder}: unexpected method {method}")
        key = row["scene"], int(row["source"]), int(row["target"]), int(row["seed"])
        if key in data[method]:
            raise ValueError(f"{folder}: duplicate trial {key}")
        width = int(row["queries"])
        if method in ("open3d_ransac_pool_edge", "open3d_fgr"):
            if width != int(row["seed_pool"]) or not 3 <= width <= 768:
                raise ValueError(f"{folder}: pool method width mismatch {key}")
        elif not 3 <= width <= 768:
            raise ValueError(f"{folder}: invalid query count {key}")
        if not 0 <= int(row["seed_pool"]) <= 768:
            raise ValueError(f"{folder}: invalid seed pool {key}")
        angle, distance = row["rotation_error_deg"], row["translation_error_m"]
        if bool(angle) != bool(distance):
            raise ValueError(f"{row['method']} {key}: incomplete pose errors")
        if angle and any(not math.isfinite(float(v)) or float(v) < 0 for v in (angle, distance)):
            raise ValueError(f"{row['method']} {key}: invalid pose errors")
        correct = bool(angle) and float(angle) <= 15 and float(distance) <= 0.30
        if str(correct) != row["pose_success"]:
            raise ValueError(f"{method} {key}: inconsistent pose label")
        elapsed, matching = float(row["verify_ms"]), float(row["match_ms"])
        if not all(math.isfinite(v) and v >= 0 for v in (elapsed, matching)):
            raise ValueError(f"{method} {key}: invalid timing")
        data[method][key] = correct, elapsed, matching, width
    keys = data["mutual"].keys()
    if len(keys) != 3768 or len({k[:3] for k in keys}) != 1256 or {k[3] for k in keys} != {42, 43, 44}:
        raise ValueError(f"{folder}: incomplete pair or seed coverage")
    for method, trials in data.items():
        if trials.keys() != keys:
            raise ValueError(f"{folder}: trial keys differ for {method}")
        if method not in ("open3d_ransac_pool_edge", "open3d_fgr") and any(
                trials[key][3] != data["mutual"][key][3] for key in keys):
            raise ValueError(f"{folder}: query counts differ for {method}")
        saved = report["summary"][method]
        successes = sum(v[0] for v in trials.values())
        elapsed = [v[1] for v in trials.values()]
        if (saved["runs"] != len(keys) or saved["pose_successes"] != successes
                or abs(saved["pose_success_rate"] - successes / len(keys)) > 1e-12
                or saved["on_time_successes"] != sum(v[0] and v[1] <= DEADLINE_MS for v in trials.values())
                or saved["deadline_misses"] != sum(v[1] > DEADLINE_MS for v in trials.values())
                or abs(saved["median_verify_ms"] - median(elapsed)) > 1e-9
                or abs(saved["max_verify_ms"] - max(elapsed)) > 1e-9
                or abs(saved["median_match_and_verify_ms"] - median(v[1] + v[2] for v in trials.values())) > 1e-9):
            raise ValueError(f"{folder}: inconsistent report summary for {method}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, default=list(DEFAULT_FOLDERS))
    args = parser.parse_args()
    if len(args.folders) != 2 or args.folders[0].resolve() == args.folders[1].resolve():
        parser.error("Provide two distinct timing passes")
    first, replay = (check_pass(folder) for folder in args.folders)
    if first["mutual"].keys() != replay["mutual"].keys():
        raise ValueError("Timing passes cover different trials")
    if all(first[m] == replay[m] for m in FINAL_METHODS):
        raise ValueError("Both passes contain identical measurements")
    print(f"{len(args.folders)} passes, {len(first['mutual']) // 3} pairs, 3 seeds, 6 methods")
    print("Method                        On time       Rate   Late   Median ms   Max ms   Match+verify ms")
    for method in FINAL_METHODS:
        rows = [*first[method].values(), *replay[method].values()]
        successful = sum(row[0] and row[1] <= DEADLINE_MS for row in rows)
        elapsed = [row[1] for row in rows]
        combined = median(row[1] + row[2] for row in rows)
        late = sum(value > DEADLINE_MS for value in elapsed)
        print(f"{method:28} {successful:4}/{len(rows)}   {successful / len(rows):7.2%}"
              f"   {late:4}   {median(elapsed):9.3f}   {max(elapsed):6.3f}   {combined:15.3f}")


if __name__ == "__main__":
    main()
