"""Open3D correspondence-based solvers on the same matches as the SHOMEI verifier.

The harness reuses the shared-query FCGF protocol from the held-out benchmark:
up to 768 forward matches and the mutual-neighbor pool for each 3DLoMatch pair
(feature seed 42, three RANSAC seeds). SHOMEI methods run alongside the Open3D
baselines on the same inputs and timer. Open3D RANSAC has no wall-clock
argument, so its iteration cap is calibrated on RedKitchen to the same median
verification time.
"""
import argparse
import csv
import gc
import gzip
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from .adaptive_ransac import adaptive_ransac
from .deadline_refit import bounded_ransac
from .fragment_benchmark import evaluate_pose, fcgf_predictions, feature_loader, reference_poses
from .fragment_data import pair_records
from .native_batch import load_native_batch

DEADLINE_MS = 2.9
QUERIES = 768
TARGETS = 5000
EPSILON = 0.10
FEATURE_SEED = 42
SEEDS = (42, 43, 44)
RESERVE_MS = 0.65
TAIL_MARGIN_MS = 1.75
OPEN3D_METHODS = ("open3d_ransac", "open3d_ransac_edge", "open3d_ransac_pool_edge", "open3d_fgr")
SHOMEI_METHODS = ("mutual", "native_shortlist_refit_large")
METHODS = SHOMEI_METHODS + OPEN3D_METHODS
EDGE_SIMILARITY = 0.9
CALIBRATION_GRIDS = {
    "open3d_ransac": (16, 20, 24, 28, 32),
    "open3d_ransac_edge": (2048, 3072, 3584, 4096, 4608, 5120),
    "open3d_ransac_pool_edge": (1536, 2048, 3072, 4096, 5120, 6144),
}
# Pooled RedKitchen dev selection across two calibration passes: highest on-time success
# with pooled median verification time <= 2.9 ms.
CALIBRATED_ITERATIONS = {
    "open3d_ransac": 20,
    "open3d_ransac_edge": 4096,
    "open3d_ransac_pool_edge": 5120,
}
FIELDS = ("scene", "source", "target", "seed", "method", "queries", "seed_pool", "match_ms",
          "verify_ms", "rotation_error_deg", "translation_error_m", "pose_success", "fit_inliers",
          "fitness", "inlier_rmse", "fitted_hypotheses", "scored_hypotheses")


def _open3d():
    import open3d as o3d
    return o3d


def _cloud(points):
    o3d = _open3d()
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64)))


def _correspondences(size):
    o3d = _open3d()
    pairs = np.column_stack((np.arange(size), np.arange(size))).astype(np.int32)
    return o3d.utility.Vector2iVector(pairs)


def _prepare_open3d(points, matched, pool):
    o3d = _open3d()
    reg = o3d.pipelines.registration
    return {
        "all": (_cloud(points), _cloud(matched), _correspondences(len(points))),
        "pool": (_cloud(points[pool]), _cloud(matched[pool]), _correspondences(len(pool))),
        "all_count": len(points),
        "pool_count": len(pool),
        "checker": [reg.CorrespondenceCheckerBasedOnEdgeLength(EDGE_SIMILARITY)],
    }


def _run_open3d(method, prepared, seed, iterations):
    """Return (RegistrationResult, elapsed_ms). Wrappers are built before timing."""
    o3d = _open3d()
    reg = o3d.pipelines.registration
    seed = int(seed)
    if method == "open3d_fgr":
        source, target, corres = prepared["pool"]
        option = reg.FastGlobalRegistrationOption(maximum_correspondence_distance=EPSILON)
        o3d.utility.random.seed(seed)
        start = perf_counter()
        result = reg.registration_fgr_based_on_correspondence(source, target, corres, option)
        return result, 1000 * (perf_counter() - start)
    if method == "open3d_ransac":
        source, target, corres = prepared["all"]
        checkers = []
    elif method == "open3d_ransac_edge":
        source, target, corres = prepared["all"]
        checkers = prepared["checker"]
    elif method == "open3d_ransac_pool_edge":
        source, target, corres = prepared["pool"]
        checkers = prepared["checker"]
    else:
        raise ValueError(f"Unknown Open3D method: {method}")
    o3d.utility.random.seed(seed)
    criteria = reg.RANSACConvergenceCriteria(max_iteration=int(iterations), confidence=0.999)
    start = perf_counter()
    result = reg.registration_ransac_based_on_correspondence(
        source, target, corres, EPSILON, reg.TransformationEstimationPointToPoint(False), 3,
        checkers, criteria)
    return result, 1000 * (perf_counter() - start)


def _open3d_fields(method, prepared, result):
    from .registration import Pose
    transformation = np.asarray(result.transformation)
    pose = Pose(transformation[:3, :3], transformation[:3, 3])
    count = prepared["pool_count"] if method in ("open3d_fgr", "open3d_ransac_pool_edge") \
        else prepared["all_count"]
    return {
        "pose": pose,
        "queries": count,
        "fit_inliers": int(round(float(result.fitness) * count)),
        "fitness": float(result.fitness),
        "inlier_rmse": float(result.inlier_rmse),
    }


def _matching_loader(archive, device, targets):
    load = feature_loader(archive, FEATURE_SEED, targets, device)

    def matches(scene, source_id, target_id, queries):
        source, source_features = load(scene, source_id)
        target, target_features = load(scene, target_id)
        start = perf_counter()
        ids, confidence, mutual = fcgf_predictions(source_features[:queries], target_features)
        match_ms = 1000 * (perf_counter() - start)
        matched = target[ids[:, 0]]
        pool = np.flatnonzero(mutual)
        alternatives = target[ids[:, 1:4]] if ids.shape[1] >= 4 else target[ids[:, 1:]][:, :, :]
        return source[:queries], matched, pool, confidence, alternatives, match_ms

    return matches


def _row(scene, source_id, target_id, seed, method, fields):
    return {"scene": scene, "source": source_id, "target": target_id, "seed": seed, "method": method,
            **fields}


def summarize(rows, methods, budget_ms=DEADLINE_MS):
    result = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        if not subset:
            continue
        elapsed = np.array([row["verify_ms"] for row in subset])
        success = np.array([bool(row["pose_success"]) for row in subset])
        on_time = success & (elapsed <= budget_ms)
        entry = {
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
        }
        inliers = [row["fit_inliers"] for row in subset if row["fit_inliers"] is not None]
        if inliers:
            entry["median_fit_inliers"] = float(np.median(inliers))
        fitness = [row["fitness"] for row in subset if row["fitness"] is not None]
        if fitness:
            entry["median_fitness"] = float(np.median(fitness))
        fitted = [row["fitted_hypotheses"] for row in subset if row["fitted_hypotheses"] is not None]
        if fitted:
            entry["median_fitted_hypotheses"] = float(np.median(fitted))
            entry["median_scored_hypotheses"] = float(np.median(
                [row["scored_hypotheses"] for row in subset if row["scored_hypotheses"] is not None]))
        result[method] = entry
    return result


def _parse_iterations(values):
    iterations = dict(CALIBRATED_ITERATIONS)
    for item in values or ():
        if "=" not in item:
            raise ValueError(f"Expected method=iterations, got {item}")
        name, value = item.split("=", 1)
        if name not in OPEN3D_METHODS or name == "open3d_fgr":
            raise ValueError(f"Unknown RANSAC method: {name}")
        iterations[name] = int(value)
    return iterations


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _base_settings(args, device, begin):
    return {
        "archive": str(args.archive), "metadata": str(args.metadata), "output": str(args.output),
        "split": args.split, "queries": args.queries, "targets": args.targets, "epsilon_m": EPSILON,
        "budget_ms": args.budget_ms, "seeds": list(args.seeds), "feature_seed": FEATURE_SEED,
        "reserve_ms": RESERVE_MS, "tail_margin_ms": TAIL_MARGIN_MS, "shared_queries": True,
        "open3d_version": _open3d().__version__,
        "open3d_threads": int(_open3d().utility.get_max_threads()),
        "edge_similarity": EDGE_SIMILARITY, "numpy": np.__version__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "elapsed_seconds_start": begin,
    }


def _finish_settings(settings, begin, rows):
    settings = dict(settings)
    settings.pop("elapsed_seconds_start", None)
    settings["elapsed_seconds"] = perf_counter() - begin
    settings["rows"] = rows
    return settings


def _calibrate(args, device):
    begin = perf_counter()
    configs = [(name, int(it)) for name, grid in CALIBRATION_GRIDS.items() for it in grid]
    configs.append(("open3d_fgr", 0))
    rows = []
    with ZipFile(args.archive) as archive:
        load_matches = _matching_loader(archive, device, args.targets)
        for _, scene, records in pair_records(args.metadata, ("3DLoMatch",), args.split,
                                              args.max_pairs_per_scene, FEATURE_SEED):
            for source_id, target_id, reference in reference_poses(records):
                points, matched, pool, confidence, alternatives, match_ms = load_matches(
                    scene, source_id, target_id, args.queries)
                prepared = _prepare_open3d(points, matched, pool)
                offset = (source_id + target_id) % len(configs)
                for method, iterations in configs[offset:] + configs[:offset]:
                    result, elapsed = _run_open3d(method, prepared, FEATURE_SEED, iterations)
                    fields = _open3d_fields(method, prepared, result)
                    rows.append(_row(scene, source_id, target_id, FEATURE_SEED, method, {
                        "queries": fields["queries"], "seed_pool": len(pool), "match_ms": match_ms,
                        "verify_ms": elapsed, **evaluate_pose(fields["pose"], reference),
                        "fit_inliers": fields["fit_inliers"], "fitness": fields["fitness"],
                        "inlier_rmse": fields["inlier_rmse"], "fitted_hypotheses": None,
                        "scored_hypotheses": None, "iterations": iterations,
                    }))
            print(f"{scene}: {len(rows)} calibration rows  {perf_counter() - begin:.1f}s", flush=True)
    summary = {}
    recommendation = {}
    for method, grid in list(CALIBRATION_GRIDS.items()) + [("open3d_fgr", (0,))]:
        summary[method] = {}
        for iterations in grid:
            subset = [row for row in rows if row["method"] == method and row["iterations"] == iterations]
            if not subset:
                continue
            elapsed = np.array([row["verify_ms"] for row in subset])
            success = np.array([bool(row["pose_success"]) for row in subset])
            summary[method][str(iterations)] = {
                "runs": len(subset),
                "on_time_successes": int((success & (elapsed <= args.budget_ms)).sum()),
                "on_time_success_rate": float((success & (elapsed <= args.budget_ms)).mean()),
                "pose_success_rate": float(success.mean()),
                "deadline_misses": int((elapsed > args.budget_ms).sum()),
                "median_verify_ms": float(np.median(elapsed)),
                "p95_verify_ms": float(np.percentile(elapsed, 95)),
                "max_verify_ms": float(elapsed.max()),
            }
        if method != "open3d_fgr":
            eligible = [it for it in grid
                        if summary[method][str(it)]["median_verify_ms"] <= args.budget_ms]
            pool = eligible or list(grid)
            recommendation[method] = max(
                pool, key=lambda it: (summary[method][str(it)]["on_time_success_rate"],
                                      -summary[method][str(it)]["median_verify_ms"]))
    settings = _base_settings(args, device, begin)
    settings.update(calibration_grids={k: list(v) for k, v in CALIBRATION_GRIDS.items()},
                    iterations=None, native_library=None, seeds=[FEATURE_SEED], runs_per_pair=1,
                    selection_rule="highest dev on-time success rate with median <= budget")
    settings = _finish_settings(settings, begin, len(rows))
    report = {"settings": settings, "recommendation": recommendation, "summary": summary}
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "calibration.csv.gz", rows, FIELDS + ("iterations",))
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(recommendation, indent=2))


def _run(args):
    begin = perf_counter()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    if args.calibrate:
        _calibrate(args, device)
        return
    iterations = _parse_iterations(args.iterations)
    methods = tuple(args.methods) if args.methods else METHODS
    kernel = load_native_batch(args.native_library) if "native_shortlist_refit_large" in methods else None
    streams = {seed: np.random.default_rng(seed).random((32768, 3)) for seed in args.seeds}
    rows = []
    warmed = False
    with ZipFile(args.archive) as archive:
        load_matches = _matching_loader(archive, device, args.targets)
        for _, scene, records in pair_records(args.metadata, ("3DLoMatch",), args.split,
                                              args.max_pairs_per_scene, FEATURE_SEED):
            for source_id, target_id, reference in reference_poses(records):
                points, matched, pool, confidence, alternatives, match_ms = load_matches(
                    scene, source_id, target_id, args.queries)
                prepared = _prepare_open3d(points, matched, pool) if any(
                    m in OPEN3D_METHODS for m in methods) else None

                def verify(method, seed, draws):
                    start = perf_counter()
                    if method == "mutual":
                        fit = adaptive_ransac(points, matched, EPSILON, pool, draws, sampler="mutual",
                                              budget_ms=args.budget_ms, reserve_ms=RESERVE_MS,
                                              confidence=confidence).fit
                        pose = fit.pose
                        fields = {"queries": len(points), "seed_pool": len(pool),
                                  "fit_inliers": int(fit.inliers.sum()), "fitness": None, "inlier_rmse": None,
                                  "fitted_hypotheses": fit.fitted_hypotheses,
                                  "scored_hypotheses": fit.scored_hypotheses}
                        elapsed = 1000 * (perf_counter() - start)
                    elif method == "native_shortlist_refit_large":
                        fit = bounded_ransac(points, matched, EPSILON, pool, draws,
                                             sampler="native_shortlist_refit_large", budget_ms=args.budget_ms,
                                             tail_margin_ms=TAIL_MARGIN_MS, native_kernel=kernel,
                                             match_evidence=(points, matched, alternatives)).fit
                        pose = fit.pose
                        fields = {"queries": len(points), "seed_pool": len(pool),
                                  "fit_inliers": int(fit.inliers.sum()), "fitness": None, "inlier_rmse": None,
                                  "fitted_hypotheses": fit.fitted_hypotheses,
                                  "scored_hypotheses": fit.scored_hypotheses}
                        elapsed = 1000 * (perf_counter() - start)
                    else:
                        result, elapsed = _run_open3d(method, prepared, seed, iterations.get(method, 0))
                        fields = _open3d_fields(method, prepared, result)
                        pose = fields.pop("pose")
                        fields.update(seed_pool=len(pool), fitness=fields.pop("fitness"),
                                      inlier_rmse=fields.pop("inlier_rmse"),
                                      fitted_hypotheses=None, scored_hypotheses=None)
                    return {"queries": fields["queries"], "seed_pool": fields["seed_pool"],
                            "match_ms": match_ms, "verify_ms": elapsed,
                            **evaluate_pose(pose, reference), "fit_inliers": fields["fit_inliers"],
                            "fitness": fields["fitness"], "inlier_rmse": fields["inlier_rmse"],
                            "fitted_hypotheses": fields["fitted_hypotheses"],
                            "scored_hypotheses": fields["scored_hypotheses"]}

                if not warmed:
                    for method in methods:
                        verify(method, args.seeds[0], streams[args.seeds[0]])
                    warmed = True
                for seed in args.seeds:
                    draws = streams[seed]
                    offset = (source_id + target_id + seed) % len(methods)
                    for method in methods[offset:] + methods[:offset]:
                        rows.append(_row(scene, source_id, target_id, seed, method,
                                         verify(method, seed, draws)))
            print(f"{scene}: {len(rows)} rows  {perf_counter() - begin:.1f}s", flush=True)
    if not rows:
        raise ValueError("No pairs matched the requested split")
    settings = _base_settings(args, device, begin)
    settings.update(iterations=iterations, native_library=str(args.native_library) if args.native_library else None)
    settings = _finish_settings(settings, begin, len(rows))
    report = {
        "settings": settings,
        "pair_count": len({(row["scene"], row["source"], row["target"]) for row in rows}),
        "summary": summarize(rows, methods, args.budget_ms),
        "by_seed": {str(seed): summarize([row for row in rows if row["seed"] == seed], methods, args.budget_ms)
                    for seed in args.seeds},
        "by_scene": {
            scene: summarize([row for row in rows if row["scene"] == scene], methods, args.budget_ms)
            for scene in sorted({row["scene"] for row in rows})
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "pairs.csv.gz", rows, FIELDS)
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
    parser.add_argument("--archive", type=Path, default=Path("data/3DMatch-heldout-full.zip"))
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--split", choices=("dev", "heldout"), default="heldout")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--budget-ms", type=float, default=DEADLINE_MS)
    parser.add_argument("--queries", type=int, default=QUERIES)
    parser.add_argument("--targets", type=int, default=TARGETS)
    parser.add_argument("--max-pairs-per-scene", type=int, default=0)
    parser.add_argument("--native-library", type=Path, default=Path(".cache/deadline_native/rigid_batch.dll"))
    parser.add_argument("--iterations", nargs="*", help="method=max_iteration overrides")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--calibrate", action="store_true",
                        help="Sweep Open3D iteration caps on the development split")
    parser.add_argument("--pause-gc", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.budget_ms) or args.budget_ms <= 0 or args.max_pairs_per_scene < 0:
        parser.error("require a finite positive budget and a nonnegative pair limit")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct nonnegative seeds")
    if args.queries < 3 or args.targets < args.queries:
        parser.error("require 3 <= queries <= targets")
    run(args)


if __name__ == "__main__":
    main()
