"""Score and validate the frozen ETH verification experiment using only the standard library."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

from shomei.blind_benchmark import (
    BUDGETS, DEV_SEEDS, GRIDS, KEY, POSE, PROFILES, TEST_SEEDS, digest, key, read_csv, write_json,
)

DEFAULT_RESULT = Path("results/blind_eth")


def labels_by_pair(rows):
    reference = {key(row): transform(row) for row in rows}
    if len(reference) != len(rows) or not reference:
        raise ValueError("Duplicate or empty reference poses")
    return reference


def transform(row):
    pose = tuple(float(row[column]) for column in POSE)
    if not all(math.isfinite(value) for value in pose):
        raise ValueError("Nonfinite pose")
    rows = tuple(pose[i : i + 3] for i in (0, 4, 8))
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    for i, j in product(range(3), repeat=2):
        if abs(dot(rows[i], rows[j]) - (i == j)) > 1e-3:
            raise ValueError("Pose rotation is not orthonormal")
    a, b, c = rows
    det = sum(a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
              for i in range(3))
    if abs(det - 1) > 1e-3:
        raise ValueError("Pose rotation is not proper")
    return pose


def measure(row, reference):
    if row["status"] != "pose":
        if row["status"] not in ("no_pose", "invalid") or any(row.get(column, "") != "" for column in POSE):
            raise ValueError("Invalid pose status or payload")
        return None, None
    pose = transform(row)
    trace = sum(pose[i] * reference[i] for i in range(12) if i % 4 != 3)
    angle = math.degrees(math.acos(max(-1, min(1, (trace - 1) / 2))))
    distance = math.dist(pose[3::4], reference[3::4])
    return angle, distance


def outcome(row, reference):
    angle, distance = measure(row, reference)
    success = angle is not None and angle <= 15 and distance <= 0.30
    elapsed = int(row["verify_ns"])
    late = elapsed > round(float(row["budget_ms"]) * 1_000_000)
    return success, success and not late, late, elapsed


def quantile(values, fraction):
    i = (len(values) - 1) * fraction
    left, right = math.floor(i), math.ceil(i)
    return values[left] + (i - left) * (values[right] - values[left])


def summarize(outcomes):
    timings = sorted(item[3] for item in outcomes)
    return {
        "trials": len(outcomes),
        "correct": sum(item[0] for item in outcomes),
        "on_time_correct": sum(item[1] for item in outcomes),
        "late": sum(item[2] for item in outcomes),
        "median_ms": median(timings) / 1e6,
        "p95_ms": quantile(timings, .95) / 1e6,
        "p99_ms": quantile(timings, .99) / 1e6,
        "max_ms": timings[-1] / 1e6,
    }


def trial(row):
    return (*key(row), int(row["seed"]), str(row["budget_ms"]), row["method"], int(row["setting"]))


def validate_rows(rows, reference, seeds, options):
    planned = {(*pair, seed, str(budget), method, setting)
               for pair in reference for seed in seeds for budget in BUDGETS
               for method, grid in options[str(budget)].items() for setting in grid}
    shared = {}
    for row in rows:
        item = trial(row)
        if item not in planned:
            raise ValueError(f"Duplicate or unplanned trial {item}")
        planned.remove(item)
        query, pool, match_time, time = map(int, (row["queries"], row["pool"], row["match_ns"], row["verify_ns"]))
        if not 0 <= pool <= query <= 768 or query < 4 or min(match_time, time) <= 0:
            raise ValueError(f"Invalid runtime/input counts: {item}")
        pair_id = key(row)
        values = query, pool, match_time
        if shared.setdefault(pair_id, values) != values:
            raise ValueError(f"Different matching inputs reported for pair {pair_id}")
    if planned:
        raise ValueError(f"Missing {len(planned)} trials")
    return shared


def pick_settings(rows, references, *, grids=GRIDS):
    reference = labels_by_pair(references)
    validate_rows(rows, reference, DEV_SEEDS, dict.fromkeys(map(str, BUDGETS), grids))
    candidates = defaultdict(list)
    for row in rows:
        identifier = str(row["budget_ms"]), row["method"], int(row["setting"])
        candidates[identifier].append(outcome(row, reference[key(row)]))
    table = [{"budget_ms": budget, "method": method, "setting": setting, **summarize(trials)}
             for (budget, method, setting), trials in sorted(candidates.items())]
    selected = {}
    for budget in BUDGETS:
        selected[str(budget)] = {}
        for method in grids:
            eligible = [row for row in table if row["budget_ms"] == str(budget) and row["method"] == method]
            # Maximize useful responses; prefer fewer misses, then lower tail latency.
            best = min(eligible, key=lambda row: (-row["on_time_correct"], row["late"], row["p95_ms"], row["setting"]))
            selected[str(budget)][method] = best["setting"]
    return selected, table


def read_predictions(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fcgf_summary(paired, shared):
    """Count matched screening and shortlist outcomes on exactly the same trials."""
    contrasts = (("shomei_screened", "shomei_unscreened"), ("shomei_screened", "shomei_three"))
    comparisons = {}
    for budget in map(str, BUDGETS):
        comparisons[budget] = []
        for left, right in contrasts:
            first = paired[budget, left]
            second = paired[budget, right]
            per_scene = defaultdict(lambda: {"left_only": 0, "right_only": 0})
            for row, success in first.items():
                scene = per_scene[row[0]]
                scene["left_only"] += int(success and not second[row])
                scene["right_only"] += int(second[row] and not success)
            comparisons[budget].append({
                "left": left, "right": right,
                "left_only": sum(scene["left_only"] for scene in per_scene.values()),
                "right_only": sum(scene["right_only"] for scene in per_scene.values()),
                "by_scene": dict(per_scene),
            })
    return {"matched_native": comparisons, "pairs_fewer_than_768_queries": sum(v[0] < 768 for v in shared.values()),
            "median_mutual_matches": median(v[1] for v in shared.values())}


def calculate(directory):
    lock_path = directory / "protocol.json"
    manifest = json.loads((directory / "prediction_manifest.json").read_text(encoding="utf-8"))
    path = directory / "predictions.csv.gz"
    if manifest["lock"] != digest(lock_path) or manifest["predictions"] != digest(path):
        raise ValueError("Prediction data or protocol changed")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    methods = PROFILES[lock.get("profile", "eth")]
    roster = directory / "roster.csv"
    labels = directory / "labels.csv"
    dev_labels = directory / "dev_labels.csv"
    dev_predictions = directory / "dev_predictions.csv.gz"
    if (digest(roster) != lock["test_roster"] or digest(labels) != lock["provenance"]["labels_sha256"]
            or digest(dev_labels) != lock["dev_labels"] or digest(dev_predictions) != lock["dev_predictions"]):
        raise ValueError("Roster, reference labels, or calibration changed")
    choice, table = pick_settings(read_predictions(dev_predictions), read_csv(dev_labels), grids=methods)
    if choice != lock["settings"] or table != lock["grid_results"]:
        raise ValueError("Calibration configuration cannot be reproduced")
    reference = labels_by_pair(read_csv(labels))
    refs = list(map(key, read_csv(roster)))
    if len(refs) != len(reference) or set(refs) != set(reference):
        raise ValueError("Roster differs from reference pairs")
    rows = read_predictions(path)
    if manifest["pairs"] != len(refs) or manifest["rows"] != len(rows):
        raise ValueError("Manifest counts differ from predictions")
    options = {b: {m: [choice[b][m]] for m in methods} for b in map(str, BUDGETS)}
    shared = validate_rows(rows, reference, TEST_SEEDS, options)
    groups = defaultdict(list)
    paired = defaultdict(dict)
    for row in rows:
        result = outcome(row, reference[key(row)])
        budget, method, scene = str(row["budget_ms"]), row["method"], row["scene"]
        groups[budget, method, "all"].append(result)
        groups[budget, method, scene].append(result)
        paired[budget, method][(*key(row), int(row["seed"]))] = result[1]
    head_to_head = {}
    for budget in map(str, BUDGETS):
        base = paired[budget, "shomei"]
        head_to_head[budget] = {
            method: {"shomei_only": sum(a and not comparison[k] for k, a in base.items()),
                     "other_only": sum(comparison[k] and not a for k, a in base.items())}
            for method in methods if method != "shomei"
            for comparison in (paired[budget, method],)
        }
    return {"test_pairs": len(refs), "seeds": list(TEST_SEEDS), "trial_count": len(rows),
            "pairs_by_scene": dict(Counter(scene for scene, *_ in refs)),
            "shared_matching_median_ms": median(x[2] for x in shared.values()) / 1e6,
            "groups": [{"budget_ms": budget, "method": method, "scene": scene, **summarize(values)}
                       for (budget, method, scene), values in sorted(groups.items())],
            "paired_on_time": head_to_head,
            **(fcgf_summary(paired, shared) if lock.get("profile") == "fcgf" else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--write", action="store_true", help="Score completed predictions and save the report.")
    args = parser.parse_args()
    calculated = calculate(args.directory)
    report = args.directory / "report.json"
    if args.write:
        if report.exists():
            raise FileExistsError(report)
        write_json(report, calculated)
    elif json.loads(report.read_text(encoding="utf-8")) != calculated:
        raise ValueError("Stored report differs from the recomputed report")
    print(f"Blind benchmark verified: {calculated['test_pairs']} pairs, {calculated['trial_count']} trials")


if __name__ == "__main__":
    main()
