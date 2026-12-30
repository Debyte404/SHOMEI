"""Recompute the archived summaries from timings and derived pose errors.

Use verify_blind_benchmark with locally built labels to recompute the errors
themselves. Raw reference transforms and scan data are kept out of the archive.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from shutil import copyfile
from statistics import median

from shomei.blind_benchmark import (
    BUDGETS, PROFILES, TEST_SEEDS, digest, key, read_csv, verify_low_overlap, write_csv, write_json,
)
from scripts.verify_blind_benchmark import (
    DEFAULT_RESULT, calculate, fcgf_summary, labels_by_pair, measure, read_predictions, summarize, trial, validate_rows,
)

ERRORS = ("rotation_error_deg", "translation_error_m")
ARTIFACTS = ("protocol.json", "roster.csv", "prediction_manifest.json",
             "predictions.csv.gz", "dev_predictions.csv.gz", "source_manifest.json",
             "runner_at_measurement.py.txt", "report.json", "pose_errors.csv.gz")


def artifact_names(protocol):
    if protocol.get("profile") == "fcgf":
        return (*ARTIFACTS, "overlaps.csv", "descriptor_validation.json")
    return ARTIFACTS


def archive(source, destination):
    report = calculate(source)
    reference = labels_by_pair(read_csv(source / "labels.csv"))
    predictions = read_predictions(source / "predictions.csv.gz")
    errors = [dict(zip(ERRORS, measure(row, reference[key(row)]))) for row in predictions]
    destination.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    files = artifact_names(protocol)
    for name in files:
        if name not in ("report.json", "pose_errors.csv.gz"):
            copyfile(source / name, destination / name)
    write_json(destination / "report.json", report)
    write_csv(destination / "pose_errors.csv.gz", ERRORS, errors)
    write_json(destination / "artifact_hashes.json", {name: digest(destination / name) for name in files})
    return verify(destination)


def verify(directory=DEFAULT_RESULT):
    hashes = json.loads((directory / "artifact_hashes.json").read_text(encoding="utf-8"))
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if hashes != {name: digest(directory / name) for name in artifact_names(protocol)}:
        raise ValueError("Archived artifacts differ from their stored hashes")
    methods = PROFILES[protocol.get("profile", "eth")]
    manifest = json.loads((directory / "prediction_manifest.json").read_text(encoding="utf-8"))
    sources = json.loads((directory / "source_manifest.json").read_text(encoding="utf-8"))
    for actual, expected in (
        (hashes["roster.csv"], protocol["test_roster"]),
        (hashes["predictions.csv.gz"], manifest["predictions"]),
        (hashes["protocol.json"], manifest["lock"]),
        (hashes["dev_predictions.csv.gz"], protocol["dev_predictions"]),
        (hashes["protocol.json"], sources["frozen_protocol_sha256"]),
        (hashes["runner_at_measurement.py.txt"], protocol["code"]["blind_benchmark.py"]),
    ):
        if actual != expected:
            raise ValueError("Protocol or prediction commitment mismatch")
    roster = list(map(key, read_csv(directory / "roster.csv")))
    if protocol.get("profile") == "fcgf":
        if hashes["overlaps.csv"] != protocol["provenance"]["overlaps_sha256"]:
            raise ValueError("Overlap audit changed since the test lock")
        verify_low_overlap(directory / "overlaps.csv", roster)
        for row in read_csv(directory / "overlaps.csv"):
            close, count = int(row["matched_points"]), int(row["source_points"])
            if not 0 <= close <= count or count == 0 or close / count != float(row["overlap"]):
                raise ValueError(f"Overlap fraction does not match the point counts: {key(row)}")
        validation = json.loads((directory / "descriptor_validation.json").read_text(encoding="utf-8"))
        if (validation["extractor"] != protocol["provenance"]["feature_extraction"]["extractor"]
                or set(validation["eth3d_holdout_scenes"]) != {scene for scene, _, _ in roster}
                or any(not row["xyz_match"] for row in validation["redkitchen"])
                or sum(row["rows"] for row in validation["redkitchen"]) != validation["descriptor_rows"]
                or max(row["max_abs_error"] for row in validation["redkitchen"]) != validation["max_abs_error"]
                or not 0 <= validation["max_abs_error"] <= 1e-6):
            raise ValueError("Descriptor parity or split audit differs from the FCGF run")
    rows = read_predictions(directory / "predictions.csv.gz")
    errors = read_predictions(directory / "pose_errors.csv.gz")
    if (not roster or len(roster) != len(set(roster)) or manifest["pairs"] != len(roster)
            or not len(rows) == len(errors) == manifest["rows"]):
        raise ValueError("Wrong or duplicate roster, prediction, or error counts")
    options = {str(budget): {method: [protocol["settings"][str(budget)][method]] for method in methods}
               for budget in BUDGETS}
    shared = validate_rows(rows, dict.fromkeys(roster), TEST_SEEDS, options)
    outcomes = defaultdict(list)
    paired = defaultdict(dict)
    for row, error in zip(rows, errors, strict=True):
        has_pose = row["status"] == "pose"
        if has_pose:
            angle, distance = (float(error[name]) for name in ERRORS)
            if not math.isfinite(angle) or not math.isfinite(distance) or not 0 <= angle <= 180 or distance < 0:
                raise ValueError(f"Invalid pose errors {error}")
            correct = angle <= 15 and distance <= .30
        else:
            if any(error.values()):
                raise ValueError("Errors recorded without a pose")
            correct = False
        duration = int(row["verify_ns"])
        late = duration > round(float(row["budget_ms"]) * 1_000_000)
        result = correct, correct and not late, late, duration
        _, _, _, _, budget, method, _ = trial(row)
        outcomes[budget, method, "all"].append(result)
        outcomes[budget, method, row["scene"]].append(result)
        paired[budget, method][(*key(row), int(row["seed"]))] = result[1]
    paired_summary = {}
    for budget in map(str, BUDGETS):
        shomei = paired[budget, "shomei"]
        paired_summary[budget] = {
            method: {"shomei_only": sum(success and not paired[budget, method][item]
                                       for item, success in shomei.items()),
                     "other_only": sum(paired[budget, method][item] and not success
                                       for item, success in shomei.items())}
            for method in methods if method != "shomei"
        }
    rebuilt = {"test_pairs": len(roster), "seeds": list(TEST_SEEDS), "trial_count": len(rows),
               "pairs_by_scene": dict(Counter(scene for scene, *_ in roster)),
               "shared_matching_median_ms": median(item[2] for item in shared.values()) / 1e6,
               "groups": [{"budget_ms": budget, "method": method, "scene": scene, **summarize(records)}
                          for (budget, method, scene), records in sorted(outcomes.items())],
               "paired_on_time": paired_summary,
               **(fcgf_summary(paired, shared) if protocol.get("profile") == "fcgf" else {})}
    if rebuilt != json.loads((directory / "report.json").read_text(encoding="utf-8")):
        raise ValueError("Archive summary does not match the trial records")
    print(f"Archived experiment verified: {rebuilt['test_pairs']} pairs, {rebuilt['trial_count']} trials")
    return rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--archive-from", type=Path)
    args = parser.parse_args()
    if args.archive_from:
        archive(args.archive_from, args.directory)
    else:
        verify(args.directory)


if __name__ == "__main__":
    main()
