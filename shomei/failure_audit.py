"""Replay recorded soft-rank searches offline against reference poses."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .certificate import _residual_conflicts
from .deadline_refit import ON_DEMAND_METHODS, _proposal_block
from .fragment_data import pair_records
from .native_batch import NativeBatch, load_native_batch
from .registration import Pose, fit_rigid


# These searches use the same 32,768-draw stream and full mutual pool.
# The diagnostic shortlist always ranks by forward evidence alone.
REPLAY_WIDTHS = {"native_soft_rank": 256, "native_dense_rank": 512, "native_dense_768": 768,
                 "native_dense_1024": 1024, **ON_DEMAND_METHODS}
# The replay reconstructs proposals using the distance screen.
REPLAY_WIDTHS.pop("native_shortlist_refit_unscreened")


def _pose_successes(poses, reference):
    rotations = poses[:, :9].reshape(-1, 3, 3)
    cosine = (np.einsum("hij,ij->h", rotations, reference.rotation) - 1) / 2
    distance = np.linalg.norm(poses[:, 9:12] - reference.translation, axis=1)
    return (cosine >= np.cos(np.deg2rad(15))) & (distance <= 0.30)


def _reference_fit(source, target, inliers):
    if np.count_nonzero(inliers) < 3:
        return None
    rotation, translation, singular = fit_rigid(source[inliers], target[inliers])
    if singular[1] <= max(1e-12, singular[0] * 1e-6):
        return None
    return Pose(rotation, translation)


def _trial_groups(paths, method):
    groups = defaultdict(list)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Each timing pass must use a distinct trial file")
    for pass_index, path in enumerate(paths, 1):
        seen = set()
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["method"] == method:
                    key = row["scene"], int(row["source"]), int(row["target"])
                    trial = key + (int(row["seed"]),)
                    if trial in seen:
                        raise ValueError(f"{path}: duplicate trial {trial}")
                    seen.add(trial)
                    elapsed = float(row["verify_ms"])
                    if not np.isfinite(elapsed) or elapsed < 0 or row["pose_success"] not in ("True", "False"):
                        raise ValueError(f"{path}: invalid timing or pose label for {trial}")
                    groups[key].append((pass_index, row))
        if not seen:
            raise ValueError(f"{path}: no trials for {method}")
    return groups


def _check_protocol(path, method, split, queries, budget_ms):
    """Older CSVs omit query width. Use the matching run report when available."""
    report = path.with_name("report.json")
    if not report.is_file():
        return
    settings = json.loads(report.read_text(encoding="utf-8"))["settings"]
    width = settings.get("wide_queries", {}).get(method, settings["queries"])
    if (settings["split"] != split or width != queries or settings["budget_ms"] != budget_ms
            or settings["feature_seed"] != 42 or settings["targets"] != 5000 or settings["epsilon_m"] != 0.10):
        raise ValueError(f"{path}: replay settings disagree with {report}")


def run(args):
    import torch
    from .fragment_benchmark import evaluate_pose, fcgf_predictions, feature_loader, reference_poses

    if args.device == "cpu":
        torch.set_num_threads(1)
    for path in args.trial_csv:
        _check_protocol(path, args.method, args.split, args.queries, args.budget_ms)
    trials = _trial_groups(args.trial_csv, args.method)
    kernel = load_native_batch(args.native_library)
    seeds = {int(row["seed"]) for recorded in trials.values() for _, row in recorded}
    draws = {seed: np.random.default_rng(seed).random((32768, 3)) for seed in seeds}
    epsilon = 0.10
    rows = []
    with ZipFile(args.archive) as archive:
        load = feature_loader(archive, 42, 5000, torch.device(args.device))
        for _, scene, records in pair_records(args.metadata, ("3DLoMatch",), args.split, 0, 42):
            for source_id, target_id, reference in reference_poses(records):
                recorded = trials.pop((scene, source_id, target_id), ())
                if not recorded:
                    continue
                source, source_features = load(scene, source_id)
                target, target_features = load(scene, target_id)
                source = source[:args.queries]
                ids, _, mutual = fcgf_predictions(source_features[:len(source)], target_features)
                matched = target[ids[:, 0]]
                pool = np.flatnonzero(mutual)
                conflicts = _residual_conflicts(source[pool], matched[pool], epsilon)
                predicted = reference.apply(source)
                residuals = np.linalg.norm(predicted[:, None] - target[ids], axis=2)
                inliers = residuals[:, 0] <= epsilon
                best_alternative = residuals.argmin(axis=1)
                nearest = target[ids[np.arange(len(ids)), best_alternative]]
                more_inliers = residuals.min(axis=1) <= epsilon
                reference_fit = _reference_fit(source, matched, inliers)
                alternative_fit = _reference_fit(source, nearest, more_inliers)
                fit_ok = evaluate_pose(reference_fit, reference)["pose_success"]
                alternative_ok = evaluate_pose(alternative_fit, reference)["pose_success"]
                scorer = NativeBatch(kernel, source, matched, epsilon)
                for seed in {int(row["seed"]) for _, row in recorded}:
                    attempted = np.concatenate([
                        _proposal_block(pool, conflicts, draws[seed][offset:offset + 2048])
                        for offset in range(0, len(draws[seed]), 2048)
                    ]) if len(pool) >= 3 else np.empty((0, 3), dtype=np.int32)
                    proposals = scorer.fit_replay(attempted)
                    correct = _pose_successes(proposals, reference)
                    shortlists = {}
                    for pass_index, record in recorded:
                        if int(record["seed"]) != seed:
                            continue
                        scored = int(record["scored_hypotheses"])
                        fitted = int(record["fitted_hypotheses"])
                        if int(record.get("queries", len(source))) != len(source):
                            raise ValueError("Recorded query count does not match the replay inputs")
                        if int(record["seed_pool"]) != len(pool) or not 0 <= scored <= fitted <= len(attempted):
                            raise ValueError("Recorded proposal counts do not match the replay inputs")
                        if scored > len(correct):
                            raise ValueError("Replay has fewer valid poses than the recorded search")
                        correct_in_budget = int(correct[:scored].sum())
                        correct_in_full_stream = int(correct.sum())
                        if args.shortlist_size and scored not in shortlists:
                            sizes = (args.shortlist_size, args.compare_shortlist_size)
                            candidates = {}
                            for size in sizes:
                                if size:
                                    shortlisted = scorer.inspect_shortlist(proposals[:scored], size)
                                    candidates[size] = int(_pose_successes(shortlisted, reference).sum())
                            shortlists[scored] = candidates
                        if float(record["verify_ms"]) > args.budget_ms:
                            outcome = "late"
                        elif record["pose_success"] == "True":
                            outcome = "success"
                        elif correct_in_budget:
                            outcome = "correct_candidate_discarded"
                        elif correct_in_full_stream:
                            outcome = "correct_candidate_later"
                        elif fit_ok:
                            outcome = "reference_top1_refit_works"
                        else:
                            outcome = "reference_top1_refit_fails"
                        rows.append({
                            "scene": scene, "source": source_id, "target": target_id, "seed": seed,
                            "pass": pass_index, "outcome": outcome, "scored": scored,
                            "reference_inliers_top1": int(inliers.sum()),
                            "reference_inliers_mutual": int(inliers[pool].sum()),
                            "reference_inliers_top8": int(more_inliers.sum()),
                            "reference_top1_refit_works": fit_ok,
                            "reference_top8_refit_works": alternative_ok,
                            "correct_candidates_in_prefix": correct_in_budget,
                            "correct_candidates_in_full_stream": correct_in_full_stream,
                        })
                        if args.shortlist_size:
                            rows[-1]["correct_candidates_in_shortlist"] = shortlists[scored][args.shortlist_size]
                        if args.compare_shortlist_size:
                            rows[-1]["correct_candidates_in_comparison_shortlist"] = shortlists[scored][
                                args.compare_shortlist_size
                            ]
            print(f"{scene} {len(rows)} replayed trials", flush=True)
    if trials or not rows:
        raise ValueError("Recorded pairs do not match the requested split and metadata")
    totals = Counter(row["outcome"] for row in rows)
    failed = [row for row in rows if row["outcome"] not in ("success", "late")]
    summary = {
        "trials": len(rows), "counts": dict(totals),
        "failures_under_three_mutual_inliers": sum(row["reference_inliers_mutual"] < 3 for row in failed),
        "failures_under_three_top1_inliers": sum(row["reference_inliers_top1"] < 3 for row in failed),
        "failures_with_top8_refit_only": sum(
            row["reference_top8_refit_works"] and not row["reference_top1_refit_works"] for row in failed
        ),
    }
    if args.shortlist_size:
        summary.update(
            shortlist_size=args.shortlist_size,
            failures_with_correct_finalist=sum(row["correct_candidates_in_shortlist"] > 0 for row in failed),
            successes_with_correct_finalist=sum(row["outcome"] == "success"
                                                and row["correct_candidates_in_shortlist"] > 0 for row in rows),
        )
    if args.compare_shortlist_size:
        summary.update(
            comparison_shortlist_size=args.compare_shortlist_size,
            failures_with_correct_comparison_finalist=sum(
                row["correct_candidates_in_comparison_shortlist"] > 0 for row in failed
            ),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--trial-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "heldout"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--method", choices=REPLAY_WIDTHS, default="native_soft_rank")
    parser.add_argument("--queries", type=int)
    parser.add_argument("--budget-ms", type=float, default=2.90)
    parser.add_argument("--shortlist-size", type=int, default=0)
    parser.add_argument("--compare-shortlist-size", type=int, default=0)
    args = parser.parse_args()
    if args.queries is None:
        args.queries = REPLAY_WIDTHS[args.method]
    if not np.isfinite(args.budget_ms) or args.budget_ms <= 0:
        parser.error("Require a finite positive budget")
    if args.queries < 3 or args.shortlist_size < 0:
        parser.error("Require at least three queries and a nonnegative shortlist size")
    if args.compare_shortlist_size and (not args.shortlist_size or args.compare_shortlist_size <= args.shortlist_size):
        parser.error("The comparison size must exceed the positive primary shortlist size")
    run(args)


if __name__ == "__main__":
    main()
