"""Measure mutual-neighbor RANSAC and certificate samplers at equal time."""
import argparse
import csv
import gc
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from .adaptive_ransac import ADAPTIVE_METHODS, adaptive_ransac
from .budget_ransac import timed_ransac
from .deadline_refit import (ALTERNATE_METHODS, BOUNDED_METHODS, DRAW_METHODS, FINALIST_WEIGHTS, REVERSE_METHODS,
                             WIDE_METHODS, bounded_ransac)
from .fragment_benchmark import evaluate_pose, fcgf_predictions, feature_loader, reference_poses, top_predictions
from .fragment_data import pair_records
from .mutual_benchmark import summarize
from .native_batch import load_native_batch


METHODS = ("mutual", "certificate_rejection", "certificate_uniform", "certificate_supported", "certificate_refill",
           "certificate_fast_filter")


def _reverse_pairs(source, target, selected, reverse, similarity):
    """Keep strong reverse-only pairs with at most one vote per source point."""
    candidate = np.flatnonzero(selected[reverse] != np.arange(len(target)))
    ranked = candidate[np.argsort(-similarity[candidate], kind="stable")]
    _, first = np.unique(reverse[ranked], return_index=True)
    chosen = ranked[np.sort(first)[:256]]
    return source[reverse[chosen]], target[chosen]


def time_summary(rows, methods, budget_ms):
    result = summarize(rows, methods)
    on_time_baseline = {
        (row["scene"], row["source"], row["target"], row["seed"]): (
            row["verify_ms"] <= budget_ms and row["pose_success"]
        )
        for row in rows if row["method"] == "mutual"
    }
    for name in methods:
        runs = [row for row in rows if row["method"] == name]
        elapsed = np.array([row["verify_ms"] for row in runs])
        on_time = (elapsed <= budget_ms) & np.array([row["pose_success"] for row in runs])
        baseline = np.array([
            on_time_baseline[row["scene"], row["source"], row["target"], row["seed"]] for row in runs
        ])
        result[name].update(
            deadline_misses=int((elapsed > budget_ms).sum()),
            mean_verify_ms=float(np.mean(elapsed)),
            p95_verify_ms=float(np.percentile(elapsed, 95)),
            p99_verify_ms=float(np.percentile(elapsed, 99)),
            max_verify_ms=float(np.max(elapsed)),
            budget_overrun_rate=float(np.mean(elapsed > budget_ms)),
            on_time_success_rate=float(np.mean(on_time)),
            on_time_successes=int(on_time.sum()),
            on_time_gained_vs_mutual=int((on_time & ~baseline).sum()),
            on_time_lost_vs_mutual=int((~on_time & baseline).sum()),
        )
        if "guided_fits" in runs[0]:
            result[name]["median_guided_fits"] = float(np.median([row["guided_fits"] for row in runs]))
            result[name]["median_local_fits"] = float(np.median([row["local_fits"] for row in runs]))
        for key in ("setup_ms", "search_ms", "refit_ms", "largest_batch_ms", "match_ms"):
            measured = [row[key] for row in runs if row.get(key) is not None]
            if measured:
                result[name][f"median_{key}"] = float(np.median(measured))
        if "match_ms" in runs[0]:
            result[name]["median_match_and_verify_ms"] = float(np.median(
                [row["match_ms"] + row["verify_ms"] for row in runs]
            ))
    return result


def _run(args):
    start = perf_counter()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    feature_seed = 42
    epsilon = 0.10
    native_kernel = load_native_batch(args.native_library) if args.native_library else None
    if args.bounded_samplers:
        control = "native_filter" if any(name.startswith("native_") for name in args.bounded_samplers) else "bounded_filter"
        methods = ("mutual", "fast_filter", "certificate_refit", control, *args.bounded_samplers)
    elif args.adaptive_samplers:
        methods = ("mutual", "fast_filter", "unique_filter", *args.adaptive_samplers)
    else:
        methods = ("mutual", "certificate_rejection", *args.samplers)
    if "adaptive_weighted" in methods:
        methods += ("weighted_filter",)
    if "confidence_adaptive" in methods:
        methods += ("confidence_filter",)
    if args.matched_fast_ms:
        methods += ("matched_fast_filter",)
    native_draws = any(name in DRAW_METHODS for name in methods)
    wide_methods = [name for name in methods if name in WIDE_METHODS]
    shared_width = WIDE_METHODS[wide_methods[0]] if args.shared_queries else None
    reverse_widths = {WIDE_METHODS[name] for name in methods if name in REVERSE_METHODS}
    alternate_methods = [name for name in methods if name in ALTERNATE_METHODS]
    draw_count = 65536 if native_draws else 32768
    streams = {seed: np.random.default_rng(seed).random((draw_count, 3)) for seed in args.seeds}
    rows = []
    warmed = False

    def verify(sampler, source, target, pool, confidence, draws, target_ids, validation, target_cloud, evidence):
        if args.bounded_samplers and sampler in ("bounded_filter", "native_filter", *BOUNDED_METHODS):
            margin = (args.fused_tail_margin_ms
                      if sampler == "native_fused" and args.fused_tail_margin_ms is not None
                      else args.tail_margin_ms)
            result = bounded_ransac(source, target, epsilon, pool, draws, sampler=sampler,
                                    budget_ms=args.budget_ms, tail_margin_ms=margin,
                                    native_kernel=native_kernel, target_ids=target_ids,
                                    validation=validation, target_cloud=target_cloud, match_evidence=evidence)
            diagnostics = {
                "guided_fits": 0, "local_fits": result.local_fits, "setup_ms": result.setup_ms,
                "search_ms": result.search_ms, "refit_ms": result.refit_ms, "largest_batch_ms": result.largest_batch_ms,
            }
            return result.fit, diagnostics
        if args.adaptive_samplers or args.bounded_samplers:
            if sampler == "matched_fast_filter":
                sampler, reserve_ms = "fast_filter", args.reserve_ms - args.matched_fast_ms
            else:
                reserve_ms = args.reserve_ms
            result = adaptive_ransac(source, target, epsilon, pool, draws, sampler=sampler,
                                     budget_ms=args.budget_ms, reserve_ms=reserve_ms, confidence=confidence)
            diagnostics = {"guided_fits": result.guided_fits, "local_fits": result.local_fits}
            if args.bounded_samplers:
                diagnostics.update(setup_ms=None, search_ms=None, refit_ms=None, largest_batch_ms=None)
            return result.fit, diagnostics
        return timed_ransac(source, target, epsilon, pool, draws, sampler=sampler,
                            budget_ms=args.budget_ms), {}

    with ZipFile(args.archive) as archive:
        load = feature_loader(archive, feature_seed, 5000, device)
        groups = pair_records(args.metadata, ("3DLoMatch",), args.split, args.max_pairs_per_scene, feature_seed)
        for _, scene, records in groups:
            for source_id, target_id, reference in reference_poses(records):
                source, source_features = load(scene, source_id)
                target, target_features = load(scene, target_id)
                query_count = shared_width or 256
                validation = source[query_count:query_count + 128:2]
                if not shared_width:
                    match_start = perf_counter()
                    ids, confidence, mutual = fcgf_predictions(source_features[:256], target_features)
                    target_ids = ids[:, 0]
                    matched = target[target_ids]
                    pool = np.flatnonzero(mutual)
                    match_ms = 1000 * (perf_counter() - match_start)
                    standard = (source[:256], matched, pool, confidence, target_ids, match_ms)
                wide = {}
                dense = {}
                reverse_matches = {}
                alternate_matches = {}
                alternate_by_count = {}
                for sampler in wide_methods:
                    count = WIDE_METHODS[sampler]
                    if sampler != "native_support_rank" and count in dense:
                        wide[sampler] = dense[count]
                        continue
                    match_start = perf_counter()
                    reverse = None
                    if sampler == "native_support_rank":
                        if len(source) > 256:
                            extra_ids, extra_confidence, _ = fcgf_predictions(source_features[256:count], target_features)
                            selected = np.concatenate((target_ids, extra_ids[:, 0]))
                            quality = np.concatenate((confidence, extra_confidence))
                        else:
                            selected, quality = target_ids, confidence
                        seeds = pool
                        prior_ms = match_ms
                    else:
                        if count in reverse_widths:
                            similarity = source_features[:count] @ target_features.T
                            dense_ids, quality, dense_mutual, reverse = top_predictions(
                                similarity, min(8, len(target_features)), return_reverse=True,
                            )
                        else:
                            dense_ids, quality, dense_mutual = fcgf_predictions(source_features[:count], target_features)
                        selected = dense_ids[:, 0]
                        seeds = np.flatnonzero(dense_mutual)
                        prior_ms = 0.0
                    wide[sampler] = (source[:count], target[selected], seeds, quality, selected,
                                     prior_ms + 1000 * (perf_counter() - match_start))
                    if sampler != "native_support_rank":
                        dense[count] = wide[sampler]
                    if reverse is not None:
                        reverse_start = perf_counter()
                        strength = similarity.gather(0, reverse[None, :]).cpu().numpy()[0]
                        reverse_source, reverse_target = _reverse_pairs(
                            source[:count], target, selected, reverse.cpu().numpy(), strength,
                        )
                        reverse_matches[count] = ((reverse_source, None, reverse_target[:, None, :]),
                                                  1000 * (perf_counter() - reverse_start))
                    if sampler != "native_support_rank":
                        for name in alternate_methods:
                            if WIDE_METHODS[name] == count:
                                limit = ALTERNATE_METHODS[name]
                                key = count, limit
                                if key not in alternate_by_count:
                                    alternate_start = perf_counter()
                                    alternatives = target[dense_ids[:, 1:limit]]
                                    alternate_by_count[key] = ((wide[sampler][0], wide[sampler][1], alternatives),
                                                               1000 * (perf_counter() - alternate_start))
                                alternate_matches[name] = alternate_by_count[key]
                if shared_width:
                    standard = dense[shared_width]
                evidence_by_method = {name: reverse_matches[WIDE_METHODS[name]]
                                      for name in methods if name in REVERSE_METHODS}
                evidence_by_method.update(alternate_matches)
                if not warmed:
                    for sampler in methods:
                        points, matches, seeds, quality, selected, _ = wide.get(sampler, standard)
                        evidence = evidence_by_method[sampler][0] if sampler in FINALIST_WEIGHTS else None
                        verify(sampler, points, matches, seeds, quality, streams[args.seeds[0]], selected, validation,
                               target, evidence)
                    warmed = True
                for seed, draws in streams.items():
                    offset = (source_id + target_id + seed) % len(methods)
                    for sampler in methods[offset:] + methods[:offset]:
                        points, matches, seeds, quality, selected, matching = wide.get(sampler, standard)
                        evidence = None
                        if sampler in FINALIST_WEIGHTS:
                            evidence, extra_ms = evidence_by_method[sampler]
                            matching += extra_ms
                        begin = perf_counter()
                        fit, diagnostics = verify(sampler, points, matches, seeds, quality, draws, selected, validation,
                                                  target, evidence)
                        elapsed = 1000 * (perf_counter() - begin)
                        rows.append({
                            "scene": scene, "source": source_id, "target": target_id, "seed": seed,
                            "method": sampler, "queries": len(points), "seed_pool": len(seeds), "match_ms": matching,
                            "fitted_hypotheses": fit.fitted_hypotheses, "scored_hypotheses": fit.scored_hypotheses,
                            "fit_inliers": int(fit.inliers.sum()), "verify_ms": elapsed,
                            **evaluate_pose(fit.pose, reference), **diagnostics,
                        })
            print(f"{scene}  {len(records)} pairs  {perf_counter() - start:.1f}s", flush=True)
    if not rows:
        raise ValueError("No benchmark pairs in the requested split")

    report = {
        "settings": {
            **vars(args), "archive": str(args.archive), "metadata": str(args.metadata), "output": str(args.output),
            "native_library": str(args.native_library) if args.native_library else None,
            "feature_seed": feature_seed, "queries": shared_width or 256, "targets": 5000, "epsilon_m": epsilon,
            "wide_queries": {name: WIDE_METHODS[name] for name in wide_methods},
            "numpy": np.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "elapsed_seconds": perf_counter() - start,
        },
        "pair_count": len({(row["scene"], row["source"], row["target"]) for row in rows}),
        "summary": time_summary(rows, methods, args.budget_ms),
        "by_seed": {str(seed): time_summary([row for row in rows if row["seed"] == seed], methods, args.budget_ms)
                    for seed in args.seeds},
        "by_scene": {
            scene: time_summary([row for row in rows if row["scene"] == scene], methods, args.budget_ms)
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
    parser.add_argument("--budget-ms", type=float, default=5.30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--samplers", choices=METHODS[2:], nargs="+", default=METHODS[2:4])
    parser.add_argument("--adaptive-samplers", choices=ADAPTIVE_METHODS, nargs="+")
    parser.add_argument("--bounded-samplers", choices=BOUNDED_METHODS, nargs="+")
    parser.add_argument("--shared-queries", action="store_true",
                        help="Use the same dense source matches and mutual pool for every control")
    parser.add_argument("--reserve-ms", type=float, default=0.45)
    parser.add_argument("--matched-fast-ms", type=float, default=0.0)
    parser.add_argument("--tail-margin-ms", type=float, default=0.60)
    parser.add_argument("--fused-tail-margin-ms", type=float)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--pause-gc", action="store_true")
    parser.add_argument("--max-pairs-per-scene", type=int, default=0)
    args = parser.parse_args()
    if args.shared_queries:
        names = args.bounded_samplers or ()
        widths = {WIDE_METHODS[name] for name in names if name in WIDE_METHODS}
        if len(widths) != 1 or "native_support_rank" in names:
            parser.error("--shared-queries requires one common dense query width and mutual pool")
        if "native_target_rank" in names or "native_spread_rank" in names:
            parser.error("Grouped scoring supports at most 256 query groups")
    if not np.isfinite(args.budget_ms) or args.budget_ms <= 0 or args.max_pairs_per_scene < 0:
        parser.error("require a finite positive time budget and a nonnegative pair limit")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.samplers)) != len(args.samplers):
        parser.error("use distinct nonnegative seeds and distinct sampler names")
    if args.adaptive_samplers and (len(set(args.adaptive_samplers)) != len(args.adaptive_samplers)
                                  or not 0 < args.reserve_ms < args.budget_ms):
        parser.error("use distinct adaptive samplers and a reserve between zero and the budget")
    if args.bounded_samplers and (
        args.adaptive_samplers or len(set(args.bounded_samplers)) != len(args.bounded_samplers)
        or not 0 < args.tail_margin_ms < args.budget_ms or not 0 < args.reserve_ms < args.budget_ms
    ):
        parser.error("use distinct bounded samplers and positive margins below the budget")
    if any(name.startswith("native_") for name in args.bounded_samplers or ()) and not args.native_library:
        parser.error("native samplers require --native-library")
    if args.fused_tail_margin_ms is not None and (
        "native_fused" not in (args.bounded_samplers or ()) or not 0 < args.fused_tail_margin_ms < args.budget_ms
    ):
        parser.error("the previous fused control requires a positive margin below the budget")
    if (not np.isfinite(args.matched_fast_ms) or args.matched_fast_ms < 0
            or (args.matched_fast_ms and (not args.adaptive_samplers or args.matched_fast_ms >= args.reserve_ms))):
        parser.error("the matched fast control requires adaptive mode and a time increment smaller than the reserve")
    run(args)


if __name__ == "__main__":
    main()
