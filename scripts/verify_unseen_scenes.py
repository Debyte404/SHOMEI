"""Check the unseen-scene FPFH passes using only the standard library."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

METHODS = ("mutual", "fast_filter", "native_shortlist_refit_large")
SCENES = ("7-scenes-chess", "analysis-by-synthesis-apt2-luke", "bundlefusion-office3",
          "rgbd-scenes-v2-scene_05", "sun3d-brown_cs_3-brown_cs3")
PAIRS_PER_SCENE = {"7-scenes-chess": 104, "analysis-by-synthesis-apt2-luke": 59,
                   "bundlefusion-office3": 60, "rgbd-scenes-v2-scene_05": 73,
                   "sun3d-brown_cs_3-brown_cs3": 29}
DEADLINE_MS = 2.9
DEFAULT_FOLDERS = (Path("results/unseen_scenes"), Path("results/unseen_scenes_replay"))


def _rows(folder):
    with gzip.open(folder / "pairs.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check_pass(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    settings = report["settings"]
    if (tuple(settings["scenes"]) != SCENES or settings["max_fragments"] != 32
            or settings["overlap_range"] != [0.10, 0.30] or settings["budget_ms"] != DEADLINE_MS
            or settings["queries"] != 768 or settings["targets"] != 5000
            or settings["epsilon_m"] != 0.10 or settings["feature_seed"] != 42
            or settings["seeds"] != [42, 43, 44] or tuple(settings["methods"]) != METHODS
            or report["pair_count"] != sum(PAIRS_PER_SCENE.values())
            or report["pairs_per_scene"] != PAIRS_PER_SCENE
            or settings["voxel_size"] != 0.05 or settings["normal_radius"] != 0.10
            or settings["feature_radius"] != 0.25):
        raise ValueError(f"{folder}: unexpected benchmark settings")
    with (folder / "selected_pairs.csv").open(encoding="utf-8", newline="") as stream:
        selected = list(csv.DictReader(stream))
    if len(selected) != report["pair_count"]:
        raise ValueError(f"{folder}: selected pair count mismatch")
    pairs = {}
    for row in selected:
        key = row["scene"], int(row["source"]), int(row["target"])
        overlap = float(row["overlap"])
        if key in pairs or not 0.10 <= overlap <= 0.30 or row["scene"] not in SCENES:
            raise ValueError(f"{folder}: invalid selected pair {key}")
        pairs[key] = overlap
    data = {method: {} for method in METHODS}
    for row in _rows(folder):
        method = row["method"]
        if method not in data:
            raise ValueError(f"{folder}: unexpected method {method}")
        key = row["scene"], int(row["source"]), int(row["target"]), int(row["seed"])
        if key in data[method] or key[:3] not in pairs:
            raise ValueError(f"{folder}: duplicate or unknown trial {key}")
        if abs(float(row["overlap"]) - pairs[key[:3]]) > 1e-9:
            raise ValueError(f"{folder}: overlap mismatch {key}")
        angle, distance = row["rotation_error_deg"], row["translation_error_m"]
        if bool(angle) != bool(distance):
            raise ValueError(f"{method} {key}: incomplete pose errors")
        if angle and any(not math.isfinite(float(v)) or float(v) < 0 for v in (angle, distance)):
            raise ValueError(f"{method} {key}: invalid pose errors")
        correct = bool(angle) and float(angle) <= 15 and float(distance) <= 0.30
        if str(correct) != row["pose_success"]:
            raise ValueError(f"{method} {key}: inconsistent pose label")
        elapsed, matching = float(row["verify_ms"]), float(row["match_ms"])
        if not all(math.isfinite(v) and v >= 0 for v in (elapsed, matching)):
            raise ValueError(f"{method} {key}: invalid timing")
        if int(row["queries"]) != int(row["queries"]) or not 3 <= int(row["queries"]) <= 768:
            raise ValueError(f"{method} {key}: invalid query count")
        if not 0 <= int(row["seed_pool"]) <= int(row["queries"]):
            raise ValueError(f"{method} {key}: invalid seed pool")
        data[method][key] = correct, elapsed, matching
    keys = set(pairs) and {(scene, source, target, seed) for scene, source, target in pairs for seed in (42, 43, 44)}
    if len(keys) != 325 * 3:
        raise ValueError("unexpected pair coverage")
    for method, trials in data.items():
        if trials.keys() != keys:
            raise ValueError(f"{folder}: incomplete or extra trials for {method}")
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
    return data, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, default=list(DEFAULT_FOLDERS))
    args = parser.parse_args()
    if len(args.folders) != 2 or args.folders[0].resolve() == args.folders[1].resolve():
        parser.error("Provide two distinct timing passes")
    (first, first_pairs), (replay, replay_pairs) = (check_pass(folder) for folder in args.folders)
    if first_pairs != replay_pairs:
        raise ValueError("Timing passes cover different pairs")
    if all(first[m] == replay[m] for m in METHODS):
        raise ValueError("Both passes contain identical measurements")
    print(f"2 passes, {len(first_pairs)} pairs in {len(SCENES)} scenes, 3 seeds, 3 methods")
    print("Method                        On time       Rate   Late   Median ms   Max ms   Match+verify ms")
    for method in METHODS:
        rows = [*first[method].values(), *replay[method].values()]
        successful = sum(row[0] and row[1] <= DEADLINE_MS for row in rows)
        elapsed = [row[1] for row in rows]
        combined = median(row[1] + row[2] for row in rows)
        late = sum(value > DEADLINE_MS for value in elapsed)
        print(f"{method:28} {successful:4}/{len(rows)}   {successful / len(rows):7.2%}"
              f"   {late:4}   {median(elapsed):9.3f}   {max(elapsed):6.3f}   {combined:15.3f}")


if __name__ == "__main__":
    main()
