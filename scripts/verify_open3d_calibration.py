"""Check the pooled Open3D iteration calibration using only the standard library."""
import argparse
import csv
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

EXPECTED = {"open3d_ransac": 20, "open3d_ransac_edge": 4096, "open3d_ransac_pool_edge": 5120}
DEADLINE_MS = 2.9
GRIDS = {
    "open3d_ransac": [16, 20, 24, 28, 32],
    "open3d_ransac_edge": [2048, 3072, 3584, 4096, 4608, 5120],
    "open3d_ransac_pool_edge": [1536, 2048, 3072, 4096, 5120, 6144],
}
FOLDERS = (Path("results/open3d_dev_calibration"), Path("results/open3d_dev_calibration_replay"))


def load_folder(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (settings["split"] != "dev" or settings["seeds"] != [42] or settings["runs_per_pair"] != 1
            or settings["rows"] != 9450 or settings["calibration_grids"] != GRIDS
            or settings["budget_ms"] != DEADLINE_MS or settings["queries"] != 768
            or settings["targets"] != 5000 or settings["epsilon_m"] != 0.10
            or settings["selection_rule"] != "highest dev on-time success rate with median <= budget"):
        raise ValueError(f"{folder}: unexpected calibration settings")
    with gzip.open(folder / "calibration.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != settings["rows"]:
        raise ValueError(f"{folder}: calibration row count mismatch")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], int(row["iterations"]))].append(row)
    expected = {(method, it) for method, grid in GRIDS.items() for it in grid} | {("open3d_fgr", 0)}
    if set(groups) != expected:
        raise ValueError(f"{folder}: unexpected calibration configurations")
    for (method, iterations), subset in groups.items():
        saved = report["summary"][method][str(iterations)]
        elapsed = [float(row["verify_ms"]) for row in subset]
        on_time = sum(row["pose_success"] == "True" and float(row["verify_ms"]) <= DEADLINE_MS
                      for row in subset)
        if (len(subset) != saved["runs"] or on_time != saved["on_time_successes"]
                or saved["deadline_misses"] != sum(value > DEADLINE_MS for value in elapsed)
                or abs(saved["median_verify_ms"] - statistics.median(elapsed)) > 1e-9
                or abs(saved["max_verify_ms"] - max(elapsed)) > 1e-9):
            raise ValueError(f"{folder}: inconsistent calibration summary for {method} {iterations}")
    return rows


def pooled(passes):
    groups = defaultdict(list)
    for rows in passes:
        for row in rows:
            groups[(row["method"], int(row["iterations"]))].append(row)
    table = {}
    for (method, iterations), subset in groups.items():
        elapsed = [float(row["verify_ms"]) for row in subset]
        on_time = sum(row["pose_success"] == "True" and float(row["verify_ms"]) <= DEADLINE_MS
                      for row in subset)
        table[(method, iterations)] = {
            "runs": len(subset),
            "on_time_successes": on_time,
            "on_time_success_rate": on_time / len(subset),
            "deadline_misses": sum(value > DEADLINE_MS for value in elapsed),
            "median_verify_ms": statistics.median(elapsed),
            "max_verify_ms": max(elapsed),
        }
    return table


def recommendation(table, budget_ms=DEADLINE_MS):
    chosen = {}
    for method, grid in GRIDS.items():
        eligible = [it for it in grid if table[(method, it)]["median_verify_ms"] <= budget_ms]
        pool = eligible or grid
        chosen[method] = max(pool, key=lambda it: (table[(method, it)]["on_time_success_rate"],
                                                   -table[(method, it)]["median_verify_ms"]))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, default=list(FOLDERS))
    args = parser.parse_args()
    if len(args.folders) != 2 or args.folders[0].resolve() == args.folders[1].resolve():
        parser.error("Provide two distinct calibration passes")
    table = pooled([load_folder(folder) for folder in args.folders])
    chosen = recommendation(table)
    if chosen != EXPECTED:
        raise ValueError(f"Pooled calibration recommendation changed: {chosen}")
    print(f"{len(args.folders)} passes, pooled development calibration")
    print("Method                      Cap   On time    Rate   Late   Median ms   Max ms")
    for method, grid in list(GRIDS.items()) + [("open3d_fgr", [0])]:
        for iterations in grid:
            row = table[(method, iterations)]
            mark = " *" if chosen.get(method) == iterations else "  "
            print(f"{method:26}{iterations:6d}{mark}{row['on_time_successes']:6d}   {row['on_time_success_rate']:6.2%}"
                  f"   {row['deadline_misses']:5d}   {row['median_verify_ms']:9.3f}   {row['max_verify_ms']:7.3f}")
    print("Selected caps:", chosen)


if __name__ == "__main__":
    main()
