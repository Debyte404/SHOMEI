"""Unseen-scene evaluation on 3DMatch training scenes with FPFH descriptors.

Scenes are from the training split of the 3DMatch benchmark (none of the eight
test scenes used elsewhere in this repository). One scene is taken per source
family: the one with the most fragments, breaking ties alphabetically. For each
scene, the first 32 fragments and all fragment pairs with source-to-target
overlap in [0.10, 0.30] are used, mirroring the 3DLoMatch low-overlap range.
Descriptors follow the SC2-PCR FPFH extraction: 5 cm voxel, normals (0.1 m,
30 nn), FPFH (0.25 m, 100 nn). The rest of the matching and verification
protocol matches the 768-query benchmark.
"""
import argparse
import csv
import gc
import gzip
import io
import json
import re
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from .adaptive_ransac import adaptive_ransac
from .deadline_refit import bounded_ransac
from .fragment_benchmark import evaluate_pose, fcgf_predictions, feature_loader
from .native_batch import load_native_batch
from .registration import Pose

DEADLINE_MS = 2.9
QUERIES = 768
TARGETS = 5000
EPSILON = 0.10
FEATURE_SEED = 42
SEEDS = (42, 43, 44)
RESERVE_MS = 0.65
TAIL_MARGIN_MS = 1.75
SCENES = ("7-scenes-chess", "analysis-by-synthesis-apt2-luke", "bundlefusion-office3",
          "rgbd-scenes-v2-scene_05", "sun3d-brown_cs_3-brown_cs3")
MAX_FRAGMENTS = 32
OVERLAP_RANGE = (0.10, 0.30)
OVERLAP_RADIUS = 0.03
VOXEL_SIZE = 0.05
NORMAL_RADIUS = 0.10
NORMAL_MAX_NN = 30
FEATURE_RADIUS = 0.25
FEATURE_MAX_NN = 100
METHODS = ("mutual", "fast_filter", "native_shortlist_refit_large")
FIELDS = ("scene", "source", "target", "overlap", "seed", "method", "queries", "seed_pool",
          "match_ms", "verify_ms", "rotation_error_deg", "translation_error_m", "pose_success",
          "fit_inliers", "fitted_hypotheses", "scored_hypotheses")


def _open3d():
    import open3d as o3d
    return o3d


def _fragment_ids(archive, scene):
    pattern = re.compile(rf"data/indoor/train/{re.escape(scene)}/cloud_bin_(\d+)\.pth$")
    ids = sorted(int(match.group(1)) for name in archive.namelist() if (match := pattern.match(name)))
    if not ids:
        raise ValueError(f"No training fragments for scene {scene}")
    return ids


def _load_cloud(archive, scene, fragment, *, split="train"):
    raw = archive.read(f"data/indoor/{split}/{scene}/cloud_bin_{fragment}.pth")
    points = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    return np.asarray(points, dtype=np.float64)


def _load_matrix(archive, scene, fragment):
    text = archive.read(f"data/indoor/train/{scene}/cloud_bin_{fragment}.info.txt").decode()
    lines = [line for line in text.splitlines() if line.strip()]
    matrix = np.array([[float(value) for value in line.split()] for line in lines[1:5]], dtype=np.float64)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError(f"Invalid fragment pose for {scene}/{fragment}")
    return matrix


def _relative_pose(source_matrix, target_matrix):
    """Source-to-target pose from fragment-to-world matrices."""
    transform = np.linalg.inv(target_matrix) @ source_matrix
    return Pose(transform[:3, :3], transform[:3, 3])


def select_pairs(archive, scenes, max_fragments=MAX_FRAGMENTS):
    """Compute low-overlap fragment pairs from world-frame point clouds."""
    o3d = _open3d()
    pairs = []
    with ZipFile(archive) as handle:
        for scene in scenes:
            ids = _fragment_ids(handle, scene)[:max_fragments]
            clouds = {fragment: _load_cloud(handle, scene, fragment) for fragment in ids}
            poses = {fragment: _load_matrix(handle, scene, fragment) for fragment in ids}
            world = {}
            for fragment in ids:
                matrix = poses[fragment]
                points = clouds[fragment] @ matrix[:3, :3].T + matrix[:3, 3]
                world[fragment] = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            count = 0
            for left in range(len(ids)):
                for right in range(left + 1, len(ids)):
                    source, target = ids[left], ids[right]
                    distances = np.asarray(world[source].compute_point_cloud_distance(world[target]))
                    overlap = float((distances <= OVERLAP_RADIUS).mean()) if len(distances) else 0.0
                    if OVERLAP_RANGE[0] <= overlap <= OVERLAP_RANGE[1]:
                        pairs.append({"scene": scene, "source": source, "target": target, "overlap": overlap})
                        count += 1
            print(f"{scene}: {len(ids)} fragments, {count} pairs in overlap range", flush=True)
    if not pairs:
        raise ValueError("No pairs in the overlap range")
    return pairs


class _DirArchive:
    """Minimal archive adapter for fragment_benchmark.feature_loader."""

    def __init__(self, root):
        self.root = Path(root)

    def read(self, path):
        return (self.root / path).read_bytes()


def _feature_path(cache, scene, fragment):
    return Path(cache) / "3DMatch" / "fragments" / scene / f"cloud_bin_{fragment}_fcgf.npz"


def ensure_features(archive, pairs, cache, scenes):
    """Cache SC2-PCR-style FPFH features in benchmark npz layout."""
    o3d = _open3d()
    reg = o3d.pipelines.registration
    needed = sorted({(scene, fragment) for scene in scenes for fragment in _needed_fragments(pairs, scene)})
    ready = 0
    with ZipFile(archive) as handle:
        for scene, fragment in needed:
            path = _feature_path(cache, scene, fragment)
            if path.is_file():
                continue
            cloud = _load_cloud(handle, scene, fragment)
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud))
            down = pcd.voxel_down_sample(VOXEL_SIZE)
            down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN))
            feature = reg.compute_fpfh_feature(
                down, o3d.geometry.KDTreeSearchParamHybrid(radius=FEATURE_RADIUS, max_nn=FEATURE_MAX_NN))
            xyz = np.asarray(down.points, dtype=np.float32)
            values = np.asarray(feature.data).T.astype(np.float32)
            if xyz.shape[0] != values.shape[0] or values.shape[1] != 33:
                raise ValueError(f"Unexpected FPFH shape for {scene}/{fragment}: {xyz.shape} {values.shape}")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, xyz=xyz, feature=values)
            ready += 1
            if ready % 25 == 0:
                print(f"  features: {ready} fragments computed", flush=True)
    return len(needed)


def _needed_fragments(pairs, scene):
    return {fragment for pair in pairs if pair["scene"] == scene for fragment in (pair["source"], pair["target"])}


def summarize(rows, methods, budget_ms=DEADLINE_MS):
    result = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        if not subset:
            continue
        elapsed = np.array([row["verify_ms"] for row in subset])
        success = np.array([bool(row["pose_success"]) for row in subset])
        on_time = success & (elapsed <= budget_ms)
        result[method] = {
            "runs": len(subset),
            "pose_successes": int(success.sum()),
            "pose_success_rate": float(success.mean()),
            "on_time_successes": int(on_time.sum()),
            "on_time_success_rate": float(on_time.mean()),
            "deadline_misses": int((elapsed > budget_ms).sum()),
            "median_verify_ms": float(np.median(elapsed)),
            "p95_verify_ms": float(np.percentile(elapsed, 95)),
            "p99_verify_ms": float(np.percentile(elapsed, 99)),
            "max_verify_ms": float(elapsed.max()),
            "median_match_and_verify_ms": float(np.median(
                [row["match_ms"] + row["verify_ms"] for row in subset])),
            "median_fit_inliers": float(np.median([row["fit_inliers"] for row in subset])),
            "median_fitted_hypotheses": float(np.median([row["fitted_hypotheses"] for row in subset])),
            "median_scored_hypotheses": float(np.median([row["scored_hypotheses"] for row in subset])),
        }
    return result


def _write_gzip_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _run(args):
    begin = perf_counter()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    scenes = tuple(args.scenes)
    pairs = select_pairs(args.archive, scenes, args.max_fragments)
    if args.max_pairs_per_scene:
        rng = np.random.default_rng(np.random.SeedSequence([FEATURE_SEED, *"pairs".encode()]))
        kept = []
        for scene in scenes:
            subset = [pair for pair in pairs if pair["scene"] == scene]
            if len(subset) > args.max_pairs_per_scene:
                chosen = sorted(rng.choice(len(subset), size=args.max_pairs_per_scene, replace=False))
                subset = [subset[index] for index in chosen]
            kept.extend(subset)
        pairs = kept
    ensure_features(args.archive, pairs, args.feature_cache, scenes)
    kernel = load_native_batch(args.native_library)
    load = feature_loader(_DirArchive(args.feature_cache), FEATURE_SEED, args.targets, device)
    streams = {seed: np.random.default_rng(seed).random((32768, 3)) for seed in args.seeds}
    poses = {}
    with ZipFile(args.archive) as handle:
        for pair in pairs:
            key = (pair["scene"], pair["source"], pair["target"])
            if key[0] not in poses:
                poses[key[0]] = {}
            for fragment in (pair["source"], pair["target"]):
                if fragment not in poses[key[0]]:
                    poses[key[0]][fragment] = _load_matrix(handle, pair["scene"], fragment)
    rows = []
    warmed = False
    for index, pair in enumerate(pairs):
        scene, source_id, target_id = pair["scene"], pair["source"], pair["target"]
        source, source_features = load(scene, source_id)
        target, target_features = load(scene, target_id)
        queries = min(args.queries, len(source))
        start = perf_counter()
        ids, confidence, mutual = fcgf_predictions(source_features[:queries], target_features)
        match_ms = 1000 * (perf_counter() - start)
        points = source[:queries]
        matched = target[ids[:, 0]]
        pool = np.flatnonzero(mutual)
        alternatives = target[ids[:, 1:4]]
        reference = _relative_pose(poses[scene][source_id], poses[scene][target_id])

        def verify(method, seed, draws):
            start = perf_counter()
            if method == "native_shortlist_refit_large":
                fit = bounded_ransac(points, matched, EPSILON, pool, draws,
                                     sampler="native_shortlist_refit_large", budget_ms=args.budget_ms,
                                     tail_margin_ms=TAIL_MARGIN_MS, native_kernel=kernel,
                                     match_evidence=(points, matched, alternatives)).fit
            else:
                fit = adaptive_ransac(points, matched, EPSILON, pool, draws, sampler=method,
                                      budget_ms=args.budget_ms, reserve_ms=RESERVE_MS,
                                      confidence=confidence).fit
            elapsed = 1000 * (perf_counter() - start)
            return {"queries": queries, "seed_pool": len(pool), "match_ms": match_ms,
                    "verify_ms": elapsed, **evaluate_pose(fit.pose, reference),
                    "fit_inliers": int(fit.inliers.sum()), "fitted_hypotheses": fit.fitted_hypotheses,
                    "scored_hypotheses": fit.scored_hypotheses}

        if not warmed:
            for method in METHODS:
                verify(method, args.seeds[0], streams[args.seeds[0]])
            warmed = True
        for seed in args.seeds:
            draws = streams[seed]
            offset = (source_id + target_id + seed) % len(METHODS)
            for method in METHODS[offset:] + METHODS[:offset]:
                rows.append({"scene": scene, "source": source_id, "target": target_id,
                             "overlap": pair["overlap"], "seed": seed, "method": method,
                             **verify(method, seed, draws)})
        if (index + 1) % 25 == 0:
            print(f"{index + 1}/{len(pairs)} pairs, {len(rows)} rows  {perf_counter() - begin:.1f}s", flush=True)
    if not rows:
        raise ValueError("No pairs evaluated")
    settings = {
        "archive": str(args.archive), "feature_cache": str(args.feature_cache), "output": str(args.output),
        "scenes": list(scenes), "max_fragments": args.max_fragments,
        "overlap_range": list(OVERLAP_RANGE), "overlap_radius": OVERLAP_RADIUS,
        "voxel_size": VOXEL_SIZE, "normal_radius": NORMAL_RADIUS, "normal_max_nn": NORMAL_MAX_NN,
        "feature_radius": FEATURE_RADIUS, "feature_max_nn": FEATURE_MAX_NN,
        "queries": args.queries, "targets": args.targets, "epsilon_m": EPSILON,
        "budget_ms": args.budget_ms, "reserve_ms": RESERVE_MS, "tail_margin_ms": TAIL_MARGIN_MS,
        "seeds": list(args.seeds), "feature_seed": FEATURE_SEED, "methods": list(METHODS),
        "native_library": str(args.native_library), "numpy": np.__version__, "torch": torch.__version__,
        "open3d": _open3d().__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "rows": len(rows), "elapsed_seconds": perf_counter() - begin,
    }
    report = {
        "settings": settings,
        "pair_count": len({(row["scene"], row["source"], row["target"]) for row in rows}),
        "pairs_per_scene": {scene: sum(1 for p in pairs if p["scene"] == scene) for scene in scenes},
        "summary": summarize(rows, METHODS, args.budget_ms),
        "by_seed": {str(seed): summarize([row for row in rows if row["seed"] == seed], METHODS,
                                         args.budget_ms) for seed in args.seeds},
        "by_scene": {scene: summarize([row for row in rows if row["scene"] == scene], METHODS,
                                      args.budget_ms) for scene in scenes},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    _write_gzip_csv(args.output / "pairs.csv.gz", rows, FIELDS)
    with (args.output / "selected_pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scene", "source", "target", "overlap"])
        writer.writeheader()
        writer.writerows(pairs)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def run(args):
    if not args.pause_gc or not gc.isenabled():
        return _run(args)
    gc.collect()
    gc.disable()
    try:
        return _run(args)
    finally:
        gc.enable()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/predator-data.zip"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, default=Path(".cache/unseen_scenes/fpfh"))
    parser.add_argument("--scenes", nargs="+", default=list(SCENES))
    parser.add_argument("--max-fragments", type=int, default=MAX_FRAGMENTS)
    parser.add_argument("--max-pairs-per-scene", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--budget-ms", type=float, default=DEADLINE_MS)
    parser.add_argument("--queries", type=int, default=QUERIES)
    parser.add_argument("--targets", type=int, default=TARGETS)
    parser.add_argument("--native-library", type=Path, default=Path(".cache/deadline_native/rigid_batch.dll"))
    parser.add_argument("--pause-gc", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.budget_ms) or args.budget_ms <= 0 or args.max_pairs_per_scene < 0:
        parser.error("require a finite positive budget and a nonnegative pair limit")
    if args.max_fragments < 3 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("require at least three fragments and distinct nonnegative seeds")
    if args.queries < 3 or args.targets < args.queries:
        parser.error("require 3 <= queries <= targets")
    run(args)


if __name__ == "__main__":
    main()
