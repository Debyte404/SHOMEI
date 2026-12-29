"""Compare certificate-filtered and ordinary mutual-neighbor RANSAC on 3DLoMatch."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from .fragment_benchmark import evaluate_pose, fcgf_predictions, feature_loader, reference_poses
from .fragment_data import pair_records
from .registration import certificate_ransac, ransac_result


METHODS = ("mutual", "mutual_double", "certificate_same_draws", "certificate_resample")


def compare(source, target, pool, triplets, trials, epsilon, offset):
    """Run all variants on one correspondence map and shared proposal stream."""
    results, times = {}, {}
    methods = METHODS[offset:] + METHODS[:offset]
    for name in methods:
        budget = 2 * trials if name == "mutual_double" else trials
        draws = triplets if name == "certificate_resample" else triplets[:budget]
        start = perf_counter()
        if name.startswith("certificate"):
            result = certificate_ransac(source, target, epsilon, draws, pool, fit_budget=budget)
        else:
            result = ransac_result(source, target, epsilon, draws, pool)
        times[name] = 1000 * (perf_counter() - start)
        results[name] = result
    for name in ("certificate_same_draws", "certificate_resample"):
        if results[name].fitted_hypotheses > results["mutual"].fitted_hypotheses:
            raise AssertionError("Certificate arm exceeded the baseline solver budget")
    return results, times


def summarize(rows, methods=METHODS):
    baseline = {
        (row["scene"], row["source"], row["target"], row["seed"]): row["pose_success"]
        for row in rows if row["method"] == "mutual"
    }
    result = {}
    for name in methods:
        subset = [row for row in rows if row["method"] == name]
        changes = [
            int(row["pose_success"]) - baseline[row["scene"], row["source"], row["target"], row["seed"]]
            for row in subset
        ]
        result[name] = {
            "runs": len(subset),
            "successes": sum(row["pose_success"] for row in subset),
            "success_rate": float(np.mean([row["pose_success"] for row in subset])),
            "gained_vs_mutual": changes.count(1),
            "lost_vs_mutual": changes.count(-1),
            "median_verify_ms": float(np.median([row["verify_ms"] for row in subset])),
            "median_hypotheses_fitted": float(np.median([row["fitted_hypotheses"] for row in subset])),
            "median_hypotheses_scored": float(np.median([row["scored_hypotheses"] for row in subset])),
            "no_pose": sum(row["rotation_error_deg"] is None for row in subset),
        }
    return result


def run(args):
    begin = perf_counter()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    feature_seed = 42
    epsilon = 0.10
    trials = 512
    proposal_limit = 16 * trials
    streams = {seed: np.random.default_rng(seed).random((proposal_limit, 3)) for seed in args.seeds}
    rows = []
    with ZipFile(args.archive) as archive:
        load = feature_loader(archive, feature_seed, 5000, device)
        groups = pair_records(args.metadata, ("3DLoMatch",), args.split, args.max_pairs_per_scene, feature_seed)
        for _, scene, records in groups:
            for source_id, target_id, reference in reference_poses(records):
                source, source_features = load(scene, source_id)
                target, target_features = load(scene, target_id)
                source = source[:256]
                ids, _, mutual = fcgf_predictions(source_features[:len(source)], target_features)
                matched = target[ids[:, 0]]
                pool = np.flatnonzero(mutual)
                for seed, triplets in streams.items():
                    offset = (source_id + target_id + seed) % len(METHODS)
                    fits, times = compare(source, matched, pool, triplets, trials, epsilon, offset)
                    # Reference geometry is used only after the pose fits are fixed.
                    reference_pool_inliers = int((reference.residuals(source[pool], matched[pool]) <= epsilon).sum())
                    for name in METHODS:
                        fit = fits[name]
                        upper = fit.pool_inlier_upper
                        if upper is not None and max(reference_pool_inliers, int(fit.inliers[pool].sum())) > upper:
                            raise AssertionError("The seed-pool certificate was violated by a rigid pose")
                        rows.append({
                            "scene": scene, "source": source_id, "target": target_id, "seed": seed,
                            "method": name, "seed_pool": len(pool), "reference_seed_inliers": reference_pool_inliers,
                            "pool_inlier_upper": upper, "compatible_proposals": fit.compatible_proposals,
                            "fitted_hypotheses": fit.fitted_hypotheses, "scored_hypotheses": fit.scored_hypotheses,
                            "fit_inliers": int(fit.inliers.sum()), "verify_ms": times[name],
                            **evaluate_pose(fit.pose, reference),
                        })
            print(f"{scene}  {len(records)} pairs  {perf_counter() - begin:.1f}s", flush=True)
    if not rows:
        raise ValueError("No pairs in the requested split")
    report = {
        "settings": {
            **vars(args), "archive": str(args.archive), "metadata": str(args.metadata), "output": str(args.output),
            "feature_seed": feature_seed, "trials": trials, "maximum_certificate_proposals": proposal_limit,
            "queries": 256, "targets": 5000, "epsilon_m": epsilon, "numpy": np.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "elapsed_seconds": perf_counter() - begin,
        },
        "pair_count": len({(row["scene"], row["source"], row["target"]) for row in rows}),
        "summary": summarize(rows),
        "by_seed": {str(seed): summarize([row for row in rows if row["seed"] == seed]) for seed in args.seeds},
        "by_scene": {
            scene: summarize([row for row in rows if row["scene"] == scene])
            for scene in sorted({row["scene"] for row in rows})
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/3DMatch-heldout-full.zip"))
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/mutual_certificate_3dlomatch"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--split", choices=("dev", "heldout"), default="heldout")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-pairs-per-scene", type=int, default=0)
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.max_pairs_per_scene < 0:
        parser.error("use distinct nonnegative seeds and a nonnegative pair limit")
    run(args)


if __name__ == "__main__":
    main()
