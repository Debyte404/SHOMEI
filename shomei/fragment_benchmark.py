"""Evaluate residual certificates on frozen 3DMatch and 3DLoMatch features."""
import argparse
import csv
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from .certificate import certify_residuals
from .fragment_data import BENCHMARKS, fragment_member, pair_records
from .fragment_report import summarize
from .registration import Pose, pose_errors, ransac, spectral_pool


MATCHERS = ("fcgf", "centered_fcgf", "unique_fcgf")
MIN_SUPPORT_RATES = (0.10, 0.25, 0.50, 0.75, 0.90)


def reference_poses(records):
    """Read target-to-source benchmark records and return source-to-target poses."""
    seen = set()
    for record in records:
        source, target, _ = map(int, record[0].split())
        matrix = np.array([row.split() for row in record[1:]], dtype=float)
        if (source, target) in seen or source == target:
            raise ValueError(f"Duplicate or self pair: {source}, {target}")
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError(f"Invalid homogeneous transform for {source}, {target}")
        u, _, vh = np.linalg.svd(matrix[:3, :3])
        rotation = u @ vh
        if np.linalg.det(rotation) < 0 or not np.allclose(rotation, matrix[:3, :3], atol=1e-3):
            raise ValueError(f"Reference rotation is not near SO(3) for {source}, {target}")
        seen.add((source, target))
        yield source, target, Pose(rotation.T, -rotation.T @ matrix[:3, 3])


def sample_features(archive, scene, fragment, count, rng, device):
    path = fragment_member(scene, fragment)
    with np.load(BytesIO(archive.read(path)), allow_pickle=False) as stored:
        points, descriptors = stored["xyz"], stored["feature"]
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or descriptors.ndim != 2
            or len(descriptors) != len(points) or not np.isfinite(points).all()
            or not np.isfinite(descriptors).all()):
        raise ValueError(f"Invalid fragment points or descriptors in {path}")
    ids = rng.permutation(len(points))[:count]
    descriptors = torch.as_tensor(descriptors[ids], dtype=torch.float32, device=device)
    return points[ids].astype(np.float64), F.normalize(descriptors, dim=1)


def feature_loader(archive, seed, count, device):
    @lru_cache(maxsize=20)
    def load(scene, fragment):
        # Scene-specific seeds keep samples independent of run order.
        sequence = np.random.SeedSequence([seed, fragment, *scene.encode("utf-8")])
        return sample_features(archive, scene, fragment, count, np.random.default_rng(sequence), device)

    return load


def top_predictions(similarity, k, *, return_reverse=False):
    scores, ids = similarity.topk(k, dim=1)
    scores, ids = scores.cpu().numpy(), ids.cpu().numpy()
    # Normalized gap in squared cosine distance, equivalent to 1 - ratio^2.
    confidence = np.clip((scores[:, 0] - scores[:, 1]) / np.maximum(1 - scores[:, 1], 1e-7), 0, 1)
    reverse = similarity.argmax(dim=0)
    reciprocal = reverse.cpu().numpy()[ids[:, 0]] == np.arange(len(ids))
    if return_reverse:
        return ids, confidence, reciprocal, reverse
    return ids, confidence, reciprocal


@torch.inference_mode()
def fcgf_predictions(source, target):
    return top_predictions(source @ target.T, min(8, len(target)))


@torch.inference_mode()
def propose(source, target, query_count):
    """Generate complete alternatives on the same source and target samples."""
    queries = source[:query_count]
    baseline = fcgf_predictions(queries, target)
    centered_source = F.normalize(queries - source.mean(dim=0), dim=1)
    centered_target = F.normalize(target - target.mean(dim=0), dim=1)
    centered = top_predictions(centered_source @ centered_target.T, 2)
    ids, confidence, _ = baseline
    distinct = ids[:, 0].copy()
    used = set()
    for query in np.argsort(-confidence, kind="stable"):
        for choice in ids[query]:
            if choice not in used:
                distinct[query] = choice
                used.add(choice)
                break
        else:
            # Maintaining complete coverage can require a duplicate.
            used.add(distinct[query])
    return {
        "fcgf": baseline,
        "centered_fcgf": centered,
        # Confidence is inherited from the first choice; changes earn zero.
        "unique_fcgf": (
            distinct[:, None],
            np.where(distinct == ids[:, 0], confidence, 0),
            baseline[2] & (distinct == ids[:, 0]),
        ),
    }


def evaluate_pair(source, target, proposals, epsilon, triplets, reference):
    rows, poses, matched_targets = {}, {}, {}
    for name, (ids, confidence, reciprocal) in proposals.items():
        predictions = ids[:, 0]
        matched = target[predictions]
        matched_targets[name] = matched
        start = perf_counter()
        cert = certify_residuals(source, matched, epsilon)
        cert_ms = 1000 * (perf_counter() - start)
        start = perf_counter()
        pose, inliers = ransac(source, matched, epsilon, triplets, np.arange(len(source)))
        ransac_ms = 1000 * (perf_counter() - start)
        if inliers.sum() > cert.inlier_upper:
            raise AssertionError(f"Rigid fit violates witness bound for {name}")
        poses[name] = pose
        rows[name] = {
            "n": len(source),
            "collision_count": len(source) - len(np.unique(predictions)),
            "pair_bound": cert.pair_bound,
            "clique_bound": cert.bound,
            "confidence": float(confidence.mean()),
            "mutual_count": int(reciprocal.sum()),
            "fit_inliers": int(inliers.sum()),
            "certificate_ms": cert_ms,
            "ransac_ms": ransac_ms,
        }

    choices = {
        "fixed_fcgf": "fcgf",
        "centered_fcgf": "centered_fcgf",
        "unique_fcgf": "unique_fcgf",
        "collision_selector": min(rows, key=lambda name: rows[name]["collision_count"]),
        "pair_selector": min(rows, key=lambda name: rows[name]["pair_bound"]),
        "clique_selector": min(rows, key=lambda name: rows[name]["clique_bound"]),
        "confidence_selector": max(rows, key=lambda name: rows[name]["confidence"]),
        "mutual_selector": max(rows, key=lambda name: rows[name]["mutual_count"]),
        "consensus_selector": max(rows, key=lambda name: rows[name]["fit_inliers"]),
    }
    # Replay pruning against the fixed-order search with all RANSAC scores. If a
    # candidate cannot beat the incumbent under ANY rigid pose, it can be skipped.
    best, skipped = "fcgf", []
    for name in MATCHERS[1:]:
        upper = rows[name]["n"] - rows[name]["clique_bound"]
        if upper <= rows[best]["fit_inliers"]:
            skipped.append(name)
        elif rows[name]["fit_inliers"] > rows[best]["fit_inliers"]:
            best = name
    if best != choices["consensus_selector"]:
        raise AssertionError("Certificate pruning changed consensus selection")

    # Standard confidence filtering followed by a separate rigid verification.
    _, confidence, reciprocal = proposals["fcgf"]
    controls = {}
    for name, pool in (
        ("mutual_fcgf_ransac", np.flatnonzero(reciprocal)),
        ("ratio_fcgf_ransac", np.flatnonzero(confidence >= 1 - 0.9 ** 2)),
    ):
        start = perf_counter()
        pose, mask = ransac(source, matched_targets["fcgf"], epsilon, triplets, pool)
        controls[name] = (pose, int(mask.sum()), (perf_counter() - start) * 1000, pool)
    start = perf_counter()
    pool = spectral_pool(source, matched_targets["fcgf"], epsilon)
    pose, mask = ransac(source, matched_targets["fcgf"], epsilon, triplets, pool)
    controls["spectral_fcgf_ransac"] = (pose, int(mask.sum()), (perf_counter() - start) * 1000, pool)

    # Reference poses enter only after proposals, all fits and choices are fixed.
    for name, row in rows.items():
        truth = reference.residuals(source, matched_targets[name]) <= epsilon
        row["reference_inliers"] = int(truth.sum())
        if row["n"] - row["reference_inliers"] < row["clique_bound"]:
            raise AssertionError(f"Reference pose violates witness bound for {name}")
        row.update(evaluate_pose(poses[name], reference))
        if name == "fcgf":
            truth_fcgf = truth
    selectors = {
        name: {
            "candidate": choice,
            "reference_inliers": rows[choice]["reference_inliers"],
            **{key: rows[choice][key] for key in ("rotation_error_deg", "translation_error_m", "pose_success")},
        }
        for name, choice in choices.items()
    }
    for name, (pose, inliers, elapsed_ms, pool) in controls.items():
        selectors[name] = {
            "candidate": "fcgf",
            "reference_inliers": rows["fcgf"]["reference_inliers"],
            "fit_inliers": inliers,
            "ms": elapsed_ms,
            "seed_pool": len(pool),
            "seed_inliers": int(truth_fcgf[pool].sum()),
            **evaluate_pose(pose, reference),
        }
    return rows, selectors, skipped


def evaluate_pose(estimate, reference):
    if estimate is None:
        return dict(rotation_error_deg=None, translation_error_m=None, pose_success=False)
    angle, distance = pose_errors(estimate, reference)
    return dict(rotation_error_deg=angle, translation_error_m=distance, pose_success=angle <= 15 and distance <= 0.30)


def run(args):
    start = perf_counter()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    triplets = rng.random((args.trials, 3))
    pairs, candidates = [], []
    with ZipFile(args.archive) as archive:
        load = feature_loader(archive, args.seed, args.targets, device)
        groups = pair_records(args.metadata, args.benchmarks, args.split, args.max_pairs_per_scene, args.seed)
        for benchmark, scene, records in groups:
            for source_id, target_id, reference in reference_poses(records):
                pair_start = perf_counter()
                source, source_features = load(scene, source_id)
                target, target_features = load(scene, target_id)
                source = source[:args.queries]
                match_start = perf_counter()
                proposals = propose(source_features, target_features, len(source))
                match_ms = 1000 * (perf_counter() - match_start)
                rows, selectors, skipped = evaluate_pair(source, target, proposals, args.epsilon, triplets, reference)
                pair = dict(benchmark=benchmark, scene=scene, source=source_id, target=target_id)
                for name, row in rows.items():
                    candidates.append({**pair, "candidate": name, **row})
                pairs.append({
                    **pair, "n": len(source), "target_count": len(target),
                    "matching_ms": match_ms, "elapsed_ms": 1000 * (perf_counter() - pair_start),
                    "selectors": selectors, "certificate_pruned_candidates": skipped,
                })
            print(f"{benchmark} {scene}  {len(records)} pairs  {perf_counter() - start:.1f}s", flush=True)
    if not pairs:
        raise ValueError("No pairs matched the requested split")
    report = {
        "settings": {
            **vars(args), "archive": str(args.archive), "metadata": str(args.metadata),
            "output": str(args.output), "numpy": np.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "elapsed_seconds": perf_counter() - start,
        },
        "summary": summarize(pairs, candidates, MIN_SUPPORT_RATES),
        "pairs": pairs,
    }
    report_json = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    (args.output / "report.json").write_text(report_json, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/3DMatch.zip"))
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", choices=BENCHMARKS, nargs="+", default=BENCHMARKS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--split", choices=("dev", "heldout", "all"), default="heldout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", type=int, default=256)
    parser.add_argument("--targets", type=int, default=5000)
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--max-pairs-per-scene", type=int, default=0)
    args = parser.parse_args()
    if not 3 <= args.queries <= args.targets or args.seed < 0 or args.trials < 1 or args.max_pairs_per_scene < 0:
        parser.error("require 3 <= queries <= targets, nonnegative seed and pair limit, and at least one trial")
    if not np.isfinite(args.epsilon) or args.epsilon <= 0:
        parser.error("epsilon must be finite and positive")
    if len(set(args.benchmarks)) != len(args.benchmarks):
        parser.error("select each benchmark at most once")
    run(args)


if __name__ == "__main__":
    main()
