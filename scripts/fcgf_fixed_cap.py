"""Label-blind fixed-cap FCGF prediction and separate post-hoc scoring."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np

from shomei.blind_benchmark import digest, feature_digest, key, read_csv, task_order, write_csv, write_json

CAP = 256
RAW_PREFIX = 256
SEEDS = (42, 43, 44)
EPSILON = 0.10
POSE_FIELDS = tuple(f"t{i}{j}" for i in range(3) for j in range(4))
POLICIES = ("screened12", "unscreened12", "screened3", "screened_split")
CANDIDATE_KINDS = ("fitcap_screened", "fitcap_unscreened",
                   "rawprefix_screened", "rawprefix_unscreened")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
DEFAULT_OUTPUT = Path(".cache/fcgf_fixedcap")
DEFAULT_ROSTER = Path("results/blind_fcgf/roster.csv")
DEFAULT_FEATURES = Path(".cache/fcgf_holdout/test/features")
DEFAULT_LOCK = Path("results/blind_fcgf/protocol.json")
DEFAULT_LABELS = Path(".cache/fcgf_holdout/scoring/labels.csv")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _pose_row(row: dict, prefix: str, pose) -> None:
    if pose is None:
        row[prefix + "_status"] = "no_pose"
        row.update({prefix + "_" + name: "" for name in POSE_FIELDS})
        return
    flat = np.asarray(pose[:12], dtype=np.float64)
    if flat.shape != (12,) or not np.isfinite(flat).all():
        raise ValueError(f"Invalid {prefix} pose")
    row[prefix + "_status"] = "pose"
    row.update({prefix + "_" + name: float(value) for name, value in zip(POSE_FIELDS, flat)})


def _selection(kernel, source, target, alternatives, scorer, finalists):
    from shomei.native_batch import FinalistEvidence
    from shomei.registration import _fit_weighted_rigid

    evidence = FinalistEvidence(kernel, source, target, alternatives, EPSILON)
    if not len(finalists):
        return finalists, None, None, None

    def rank(row):
        return row[14] + 0.75 * evidence.score(row), -row[13]

    forward = max(finalists, key=lambda row: (row[14], -row[13]))
    best = max(finalists, key=rank)
    final = best
    if best[12] >= 3:
        assigned, weights = evidence.reassign(best)
        if weights is not None:
            rotation, translation, singular = _fit_weighted_rigid(source, assigned, weights[None])
            if singular[0, 1] > 1e-12:
                scorer.rank_refits(rotation, translation)
                refit = scorer.parameters()
                if rank(refit) >= rank(best):
                    final = refit
    return finalists, forward, best, final


def _save_pose_rows(output: Path, rows: list[dict]) -> Path:
    path = output / "predictions.csv.gz"
    fields = list(rows[0])
    write_csv(path, fields, rows)
    return path


def predict(args) -> None:
    for name in THREAD_VARS:
        os.environ[name] = "1"
    import psutil
    import torch
    from shomei.certificate import _residual_conflicts
    from shomei.deadline_refit import _proposal_block
    from shomei.fragment_benchmark import feature_loader, fcgf_predictions
    from shomei.native_batch import NativeBatch, load_native_batch
    from shomei.registration import _sample_pool
    from shomei.unseen_scenes import _DirArchive

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    cases = task_order(read_csv(args.roster))
    if len(cases) != 299 or digest(args.roster) != lock["test_roster"]:
        raise ValueError("Roster does not match the 299-pair frozen FCGF lock")
    if feature_digest(args.features, cases) != lock["test_features"]:
        raise ValueError("FCGF feature files differ from the frozen lock")
    if tuple(lock["test_seeds"]) != SEEDS or lock.get("profile") != "fcgf":
        raise ValueError("Unexpected test seeds or benchmark profile")
    locked_cpu = lock["hardware"]["cpu_affinity"][0]
    cpu = locked_cpu if args.cpu is None else args.cpu
    if cpu != locked_cpu:
        raise ValueError(f"Use the frozen single logical CPU {locked_cpu}")
    process = psutil.Process()
    process.cpu_affinity([cpu])
    if process.cpu_affinity() != [cpu]:
        raise RuntimeError("Failed to pin the fixed-cap run to its locked CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    kernel = load_native_batch(args.native_library)
    load = feature_loader(_DirArchive(args.features), 42, 5000, torch.device("cpu"))
    streams = {seed: np.random.default_rng(seed).random((32768, 3)) for seed in SEEDS}
    stream_hash = hashlib.sha256()
    for seed in SEEDS:
        stream_hash.update(str(seed).encode("ascii"))
        stream_hash.update(np.ascontiguousarray(streams[seed]).tobytes())

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    candidate_rows: list[dict] = []
    finalist_rows: list[dict] = []
    candidate_blocks: list[np.ndarray] = []
    finalist_blocks: list[np.ndarray] = []

    def add_block(index_rows, blocks, key_fields, poses, fit_attempts):
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 12)
        start = sum(len(block) for block in blocks)
        blocks.append(poses)
        index_rows.append({**key_fields, "fit_attempts": int(fit_attempts),
                           "start": start, "count": len(poses)})

    for pair_index, case in enumerate(cases, 1):
        scene, left, right = case
        source, source_features = load(scene, left)
        target, target_features = load(scene, right)
        ids, _, mutual = fcgf_predictions(source_features[:768], target_features)
        source = source[:768]
        paired = target[ids[:, 0]]
        alternatives = target[ids[:, 1:4]]
        pool = np.flatnonzero(mutual)
        conflicts = _residual_conflicts(source[pool], paired[pool], EPSILON)
        for seed in SEEDS:
            draws = streams[seed]

            # The equal-fit-cap screened stream consumes as many raw draws as
            # needed to collect 256 distinct-index, geometrically compatible fits.
            screened_runs = {}
            for policy, slots, alternate_capacity in (
                ("screened12", 12, 0), ("screened3", 3, 0), ("screened_split", 6, 6),
            ):
                scorer = NativeBatch(kernel, source, paired, EPSILON)
                scorer.prepare_draws(pool, None, unique=False)
                scorer.prepare_shortlist(slots, alternates=alternatives,
                                         alternate_capacity=alternate_capacity)
                raw_draws, fit_attempts, valid_poses = scorer.evaluate_draws(draws, CAP)
                if pool.size >= 3:
                    accepted = _proposal_block(pool, conflicts, draws[:raw_draws])
                else:
                    accepted = np.empty((0, 3), dtype=np.int32)
                if len(accepted) != fit_attempts:
                    raise RuntimeError(f"Screen replay count differs for {case}, seed {seed}")
                candidates = scorer.fit_replay(accepted)
                if len(candidates) != valid_poses:
                    raise RuntimeError(f"Screen replay validity differs for {case}, seed {seed}")
                finalists = scorer.finalists()
                if policy == "screened12":
                    screened_runs["counts"] = (raw_draws, fit_attempts, valid_poses)
                    screened_runs["candidates"] = candidates
                    add_block(candidate_rows, candidate_blocks,
                              {"scene": scene, "source": left, "target": right, "seed": seed,
                               "kind": "fitcap_screened"}, candidates, fit_attempts)
                elif screened_runs["counts"] != (raw_draws, fit_attempts, valid_poses):
                    raise RuntimeError("Screened finalist policies saw different proposal streams")

                finalists, forward, ranked, refit = _selection(
                    kernel, source, paired, alternatives, scorer, finalists)
                trial = {"scene": scene, "source": left, "target": right, "seed": seed,
                         "policy": policy, "raw_draws": raw_draws,
                         "fit_attempts": fit_attempts, "valid_poses": valid_poses,
                         "finalist_count": len(finalists)}
                for stage, pose in (("forward", forward), ("ranked", ranked), ("refit", refit)):
                    _pose_row(trial, stage, pose)
                rows.append(trial)
                add_block(finalist_rows, finalist_blocks,
                          {"scene": scene, "source": left, "target": right, "seed": seed,
                           "policy": policy}, finalists[:, :12], fit_attempts)

            # Unscreened arm: first 256 distinct-index draws, then the same
            # 12-pose retention, ranking, and refit code as screened12.
            samples, distinct = _sample_pool(draws, len(pool))
            positions = np.flatnonzero(distinct)[:CAP]
            raw_draws = int(positions[-1] + 1) if len(positions) else 0
            proposals = pool[samples[positions]] if len(positions) else np.empty((0, 3), np.int32)
            unscreened = NativeBatch(kernel, source, paired, EPSILON)
            candidates = unscreened.fit_replay(proposals)
            add_block(candidate_rows, candidate_blocks,
                      {"scene": scene, "source": left, "target": right, "seed": seed,
                       "kind": "fitcap_unscreened"}, candidates, len(proposals))
            finalists = unscreened.inspect_shortlist(candidates, 12)
            finalists, forward, ranked, refit = _selection(
                kernel, source, paired, alternatives, unscreened, finalists)
            trial = {"scene": scene, "source": left, "target": right, "seed": seed,
                     "policy": "unscreened12", "raw_draws": raw_draws,
                     "fit_attempts": len(proposals), "valid_poses": len(candidates),
                     "finalist_count": len(finalists)}
            for stage, pose in (("forward", forward), ("ranked", ranked), ("refit", refit)):
                _pose_row(trial, stage, pose)
            rows.append(trial)
            add_block(finalist_rows, finalist_blocks,
                      {"scene": scene, "source": left, "target": right, "seed": seed,
                       "policy": "unscreened12"}, finalists[:, :12], len(proposals))

            # Secondary diagnostic: identical first 256 raw triplets, with
            # screening allowed to reduce the number of accepted fits.
            prefix_draws = draws[:RAW_PREFIX]
            prefix_samples, prefix_distinct = _sample_pool(prefix_draws, len(pool))
            unscreened_prefix = pool[prefix_samples[prefix_distinct]]
            screened_prefix = _proposal_block(pool, conflicts, prefix_draws) if pool.size >= 3 else np.empty((0, 3), np.int32)
            for kind, proposals in (("rawprefix_unscreened", unscreened_prefix),
                                    ("rawprefix_screened", screened_prefix)):
                prefix_poses = NativeBatch(kernel, source, paired, EPSILON).fit_replay(proposals)
                add_block(candidate_rows, candidate_blocks,
                          {"scene": scene, "source": left, "target": right, "seed": seed,
                           "kind": kind}, prefix_poses, len(proposals))

        if pair_index % 25 == 0 or pair_index == len(cases):
            print(f"{pair_index}/{len(cases)} pairs; {len(rows)} policy rows", flush=True)

    if len(rows) != len(cases) * len(SEEDS) * len(POLICIES):
        raise ValueError("Unexpected number of policy predictions")
    prediction_path = _save_pose_rows(output, rows)
    candidate_path = output / "candidate_poses.npz"
    finalist_path = output / "finalist_poses.npz"
    np.savez_compressed(candidate_path, poses=np.concatenate(candidate_blocks, axis=0))
    np.savez_compressed(finalist_path, poses=np.concatenate(finalist_blocks, axis=0))
    write_csv(output / "candidate_index.csv", list(candidate_rows[0]), candidate_rows)
    write_csv(output / "finalist_index.csv", list(finalist_rows[0]), finalist_rows)
    protocol = {
        "version": 1,
        "profile": "fcgf",
        "base_protocol_sha256": digest(args.lock),
        "test_roster_sha256": digest(args.roster),
        "test_features_sha256": lock["test_features"],
        "test_labels_sha256_commitment": lock["provenance"]["labels_sha256"],
        "pairs": len(cases), "seeds": list(SEEDS), "pair_seed_trials": len(cases) * len(SEEDS),
        "fit_cap": CAP, "raw_prefix_triplets": RAW_PREFIX,
        "epsilon_m": EPSILON, "success_rotation_degrees": 15.0,
        "success_translation_m": 0.30,
        "screened_stream": "native geometric conflict test, on demand",
        "unscreened_stream": "first 256 distinct-index draws from the same seed stream",
        "seed_stream_sha256": stream_hash.hexdigest(),
        "cpu_affinity": [cpu], "threads": dict.fromkeys(THREAD_VARS, "1"),
        "native_library_sha256": digest(args.native_library),
        "runner_sha256": digest(Path(__file__).resolve()),
        "predictions_sha256": digest(prediction_path),
        "candidates_sha256": digest(candidate_path),
        "finalists_sha256": digest(finalist_path),
        "candidate_index_sha256": digest(output / "candidate_index.csv"),
        "finalist_index_sha256": digest(output / "finalist_index.csv"),
        "labels_read_during_prediction": False,
    }
    write_json(output / "protocol.json", protocol)
    print(f"Predicted {len(rows)} label-blind policy rows")


def _load_index(path: Path):
    return read_csv(path)


def _key(row):
    return row["scene"], int(row["source"]), int(row["target"]), int(row["seed"])


def _successes(poses: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if len(poses) == 0:
        return np.empty(0, dtype=bool)
    from shomei.failure_audit import _pose_successes
    from shomei.registration import Pose
    matrix = np.asarray(reference, dtype=np.float64).reshape(3, 4)
    pose = Pose(matrix[:, :3], matrix[:, 3])
    return _pose_successes(np.asarray(poses, dtype=np.float64), pose)


def _validated_pose_index(rows, poses, expected, kind_field, name):
    if poses.ndim != 2 or poses.shape[1] != 12 or not np.isfinite(poses).all():
        raise ValueError(f"Invalid {name} pose array")
    actual = {}
    intervals = []
    for row in rows:
        k = (*_key(row), row[kind_field])
        if k in actual:
            raise ValueError(f"Duplicate {name} key {k}")
        start, count = int(row["start"]), int(row["count"])
        if start < 0 or count < 0 or start + count > len(poses):
            raise ValueError(f"Out-of-range {name} slice {k}")
        actual[k] = count
        intervals.append((start, start + count, k))
    if set(actual) != expected:
        raise ValueError(f"{name} index does not cover the expected pair/seed keys")
    cursor = 0
    for start, end, k in sorted(intervals):
        if start != cursor:
            raise ValueError(f"{name} slices overlap or leave a gap at {k}")
        cursor = end
    if cursor != len(poses):
        raise ValueError(f"{name} index does not cover the full pose array")
    return {(*_key(row), row[kind_field]): poses[int(row["start"]):int(row["start"]) + int(row["count"])]
            for row in rows}


def _pose_from_csv(row: dict, stage: str):
    if row[stage + "_status"] != "pose":
        return None
    return np.asarray([float(row[stage + "_" + name]) for name in POSE_FIELDS], dtype=np.float64)


def _summarize(items: list[dict], field: str, scene: str | None = None) -> dict:
    selected = [row for row in items if scene is None or row["scene"] == scene]
    count = sum(bool(row[field]) for row in selected)
    return {"trials": len(selected), "successes": count,
            "rate": count / len(selected) if selected else 0.0}


def _timed_success(row: dict, reference: np.ndarray) -> bool:
    if row["status"] != "pose":
        return False
    pose = np.asarray([float(row[name]) for name in POSE_FIELDS], dtype=np.float64).reshape(3, 4)
    truth = np.asarray(reference, dtype=np.float64).reshape(3, 4)
    cosine = (float(np.sum(pose[:, :3] * truth[:, :3])) - 1.0) / 2.0
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    distance = float(np.linalg.norm(pose[:, 3] - truth[:, 3]))
    return (angle <= 15.0 and distance <= 0.30
            and int(row["verify_ns"]) <= round(float(row["budget_ms"]) * 1_000_000))


def _support_analysis(features: Path, roster_path: Path, references: dict,
                      overlap_path: Path, output: Path) -> dict:
    import torch
    from shomei.fragment_benchmark import feature_loader, fcgf_predictions
    from shomei.registration import Pose
    from shomei.unseen_scenes import _DirArchive

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    load = feature_loader(_DirArchive(features), 42, 5000, torch.device("cpu"))
    overlaps = {key(row): float(row["overlap"]) for row in read_csv(overlap_path)}
    cases = task_order(read_csv(roster_path))
    details = []
    for index, case in enumerate(cases, 1):
        scene, source_id, target_id = case
        source, source_features = load(scene, source_id)
        target, target_features = load(scene, target_id)
        ids, _, mutual = fcgf_predictions(source_features[:768], target_features)
        source = source[:768]
        matrix = np.asarray(references[case], dtype=np.float64).reshape(3, 4)
        truth = Pose(matrix[:, :3], matrix[:, 3])
        aligned = truth.apply(source)
        predicted = target[ids[:, 0]]
        top1 = np.linalg.norm(aligned - predicted, axis=1) <= EPSILON
        top4 = np.linalg.norm(aligned[:, None, :] - target[ids[:, :4]], axis=2).min(axis=1) <= EPSILON
        mutual_inliers = int(top1[mutual].sum())
        details.append({"scene": scene, "source": source_id, "target": target_id,
                        "queries": len(source), "top1_inliers": int(top1.sum()),
                        "top4_supported_queries": int(top4.sum()),
                        "mutual_matches": int(mutual.sum()), "mutual_inliers": mutual_inliers,
                        "overlap": overlaps[case]})
        if index % 50 == 0 or index == len(cases):
            print(f"support audit {index}/{len(cases)} pairs", flush=True)
    write_csv(output / "correspondence_support.csv", list(details[0]), details)

    def summarize(items):
        queries = sum(row["queries"] for row in items)
        top1 = sum(row["top1_inliers"] for row in items)
        top4 = sum(row["top4_supported_queries"] for row in items)
        mutual = sum(row["mutual_matches"] for row in items)
        mutual_inliers = sum(row["mutual_inliers"] for row in items)
        return {"pairs": len(items), "queries": queries, "top1_inliers": top1,
                "top1_inlier_rate": top1 / queries if queries else 0.0,
                "top4_supported_queries": top4,
                "top4_support_rate": top4 / queries if queries else 0.0,
                "mutual_matches": mutual, "mutual_inliers": mutual_inliers,
                "mutual_inlier_rate": mutual_inliers / mutual if mutual else 0.0,
                "pairs_with_zero_mutual_inliers": sum(row["mutual_inliers"] == 0 for row in items),
                "overlap_min": min(row["overlap"] for row in items),
                "overlap_median": float(np.median([row["overlap"] for row in items])),
                "overlap_max": max(row["overlap"] for row in items)}

    support = {"all": summarize(details)}
    for scene in sorted({row["scene"] for row in details}):
        support[scene] = summarize([row for row in details if row["scene"] == scene])
    return {"by_scene": support, "details": details}


def _timed_screening_diagnostics(path: Path, references: dict, support_rows: list[dict]) -> dict:
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {}
    for row in rows:
        if row["method"] not in ("shomei_screened", "shomei_unscreened"):
            continue
        case = (row["scene"], int(row["source"]), int(row["target"]))
        pair_seed = (*case, int(row["seed"]), str(row["budget_ms"]))
        arm = row["method"]
        if pair_seed in pairs and arm in pairs[pair_seed]:
            raise ValueError(f"Duplicate timed screening result {pair_seed}/{arm}")
        pairs.setdefault(pair_seed, {})[arm] = _timed_success(row, references[case])
    match_support = {(row["scene"], int(row["source"]), int(row["target"])): row for row in support_rows}
    result = {}
    for budget in ("2.9", "10", "30"):
        per_scene = {}
        all_counts = {"trials": 0, "screened_only": 0, "unscreened_only": 0,
                      "both": 0, "neither": 0}
        for scene in sorted({key_[0] for key_ in pairs if key_[4] == budget}):
            selected = [(k, v) for k, v in pairs.items() if k[0] == scene and k[4] == budget]
            counts = {"trials": len(selected), "screened_only": 0, "unscreened_only": 0,
                      "both": 0, "neither": 0}
            for _, arms in selected:
                a = arms["shomei_screened"]
                b = arms["shomei_unscreened"]
                counts["screened_only"] += int(a and not b)
                counts["unscreened_only"] += int(b and not a)
                counts["both"] += int(a and b)
                counts["neither"] += int(not a and not b)
            per_scene[scene] = counts
            for name in all_counts:
                all_counts[name] += counts[name]
        result[budget] = {"all": all_counts, "by_scene": per_scene}

    bench = [key_ for key_ in pairs if key_[0] == "sfm_bench" and key_[4] == "2.9"]
    sample = {"screened_only": [], "unscreened_only": []}
    for pair_seed in bench:
        arms = pairs[pair_seed]
        category = ("screened_only" if arms["shomei_screened"] and not arms["shomei_unscreened"]
                    else "unscreened_only" if arms["shomei_unscreened"] and not arms["shomei_screened"]
                    else None)
        if category:
            detail = match_support[pair_seed[:3]]
            sample[category].append({"top1_inliers": detail["top1_inliers"],
                                     "mutual_matches": detail["mutual_matches"],
                                     "mutual_inliers": detail["mutual_inliers"]})
    bench_support = {}
    for category, items in sample.items():
        bench_support[category] = {"trials": len(items),
                                   "mean_top1_inliers": (float(np.mean([x["top1_inliers"] for x in items]))
                                                         if items else 0.0),
                                   "mean_mutual_inliers": (float(np.mean([x["mutual_inliers"] for x in items]))
                                                            if items else 0.0),
                                   "mean_mutual_inlier_rate": (
                                       float(np.mean([x["mutual_inliers"] / x["mutual_matches"]
                                                      if x["mutual_matches"] else 0.0 for x in items]))
                                       if items else 0.0)}
    return {"by_budget_ms": result, "sfm_bench_2_9ms_support_by_outcome": bench_support}


def _paired(rows: list[dict], left_policy: str, right_policy: str, field: str,
            scene: str | None = None) -> dict:
    left = {_key(row): bool(row[field]) for row in rows
            if row["policy"] == left_policy and (scene is None or row["scene"] == scene)}
    right = {_key(row): bool(row[field]) for row in rows
             if row["policy"] == right_policy and (scene is None or row["scene"] == scene)}
    if left.keys() != right.keys():
        raise ValueError("Paired policy trial keys differ")
    gains = sum(a and not right[k] for k, a in left.items())
    losses = sum(right[k] and not a for k, a in left.items())
    return {"left": left_policy, "right": right_policy, "trials": len(left),
            "left_only": gains, "right_only": losses, "net": gains - losses}


def score(args) -> None:
    from shomei.blind_benchmark import digest, read_csv, write_csv, write_json

    root = args.directory
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    for path, key_name in ((root / "predictions.csv.gz", "predictions_sha256"),
                           (root / "candidate_poses.npz", "candidates_sha256"),
                           (root / "finalist_poses.npz", "finalists_sha256"),
                           (root / "candidate_index.csv", "candidate_index_sha256"),
                           (root / "finalist_index.csv", "finalist_index_sha256")):
        if digest(path) != protocol[key_name]:
            raise ValueError(f"Frozen input changed: {path.name}")
    labels_path = args.labels
    if digest(labels_path) != protocol["test_labels_sha256_commitment"]:
        raise ValueError("Reference label file differs from the blind protocol commitment")
    locked_roster = read_csv(args.roster)
    if digest(args.roster) != protocol["test_roster_sha256"]:
        raise ValueError("Roster changed since prediction")
    if feature_digest(args.features, task_order(locked_roster)) != protocol["test_features_sha256"]:
        raise ValueError("Feature files changed since prediction")
    labels = read_csv(labels_path)
    references = {}
    for row in labels:
        matrix = np.asarray([float(row[name]) for name in POSE_FIELDS], dtype=np.float64)
        if matrix.shape != (12,) or not np.isfinite(matrix).all():
            raise ValueError("Invalid reference transform")
        if key(row) in references:
            raise ValueError("Duplicate reference transform")
        references[key(row)] = matrix
    if len(references) != protocol["pairs"]:
        raise ValueError("Reference label count differs from frozen roster")

    candidate_index = _load_index(root / "candidate_index.csv")
    finalist_index = _load_index(root / "finalist_index.csv")
    with np.load(root / "candidate_poses.npz", allow_pickle=False) as archive:
        candidates = archive["poses"]
    with np.load(root / "finalist_poses.npz", allow_pickle=False) as archive:
        finalists = archive["poses"]
    expected_trials = {(scene, left, right, seed)
                       for scene, left, right in references for seed in SEEDS}
    if set(references) != {key(row) for row in locked_roster}:
        raise ValueError("Reference pairs differ from the locked roster")
    expected_candidate_keys = {(*trial, kind) for trial in expected_trials for kind in CANDIDATE_KINDS}
    expected_finalist_keys = {(*trial, policy) for trial in expected_trials for policy in POLICIES}
    candidate_map = _validated_pose_index(candidate_index, candidates, expected_candidate_keys,
                                          "kind", "candidate")
    finalist_map = _validated_pose_index(finalist_index, finalists, expected_finalist_keys,
                                         "policy", "finalist")

    with gzip.open(root / "predictions.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    expected_prediction_keys = {(*trial, policy) for trial in expected_trials for policy in POLICIES}
    prediction_keys = [(*_key(row), row["policy"]) for row in predictions]
    if len(prediction_keys) != len(set(prediction_keys)) or set(prediction_keys) != expected_prediction_keys:
        raise ValueError("Prediction rows differ from the locked roster, seeds, or policies")
    scored = []
    stage_fields = ("forward", "ranked", "refit")
    for row in predictions:
        pair_seed = _key(row)
        reference = references[pair_seed[:3]]
        policy = row["policy"]
        arm = "screened" if policy.startswith("screened") else "unscreened"
        cap_poses = candidate_map[(*pair_seed, "fitcap_" + arm)]
        prefix_poses = candidate_map[(*pair_seed, "rawprefix_" + arm)]
        final_list = finalist_map[(*pair_seed, policy)]
        cap_hits = _successes(cap_poses, reference)
        prefix_hits = _successes(prefix_poses, reference)
        finalist_hits = _successes(final_list, reference)
        record = {k: row[k] for k in ("scene", "source", "target", "seed", "policy",
                                     "raw_draws", "fit_attempts", "valid_poses", "finalist_count")}
        record.update({"fitcap_generated_correct": bool(cap_hits.any()),
                       "fitcap_correct_candidates": int(cap_hits.sum()),
                       "rawprefix_generated_correct": bool(prefix_hits.any()),
                       "rawprefix_correct_candidates": int(prefix_hits.sum()),
                       "retained_correct": bool(finalist_hits.any()),
                       "retained_correct_candidates": int(finalist_hits.sum())})
        for stage in stage_fields:
            pose = _pose_from_csv(row, stage)
            hit = bool(_successes(pose.reshape(1, 12), reference)[0]) if pose is not None else False
            record[stage + "_correct"] = hit
        scored.append(record)

    output_rows = root / "scored_predictions.csv.gz"
    write_csv(output_rows, list(scored[0]), scored)
    groups = []
    metrics = ("fitcap_generated_correct", "rawprefix_generated_correct", "retained_correct",
               "forward_correct", "ranked_correct", "refit_correct")
    for policy in POLICIES:
        subset = [row for row in scored if row["policy"] == policy]
        for metric in metrics:
            overall = _summarize(subset, metric)
            groups.append({"policy": policy, "stage": metric, "scene": "all", **overall})
            for scene in sorted({row["scene"] for row in subset}):
                groups.append({"policy": policy, "stage": metric, "scene": scene,
                               **_summarize(subset, metric, scene)})
    pairwise = {}
    for metric in metrics:
        pairwise[metric] = {
            "screened12_vs_unscreened12": _paired(scored, "screened12", "unscreened12", metric),
            "screened12_vs_screened3": _paired(scored, "screened12", "screened3", metric),
            "screened12_vs_screened_split": _paired(scored, "screened12", "screened_split", metric),
        }
        pairwise[metric]["by_scene"] = {
            scene: {
                "screened12_vs_unscreened12": _paired(scored, "screened12", "unscreened12", metric, scene),
                "screened12_vs_screened3": _paired(scored, "screened12", "screened3", metric, scene),
                "screened12_vs_screened_split": _paired(scored, "screened12", "screened_split", metric, scene),
            }
            for scene in sorted({row["scene"] for row in scored})
        }
    report = {"protocol": "fixed 256 fit opportunities plus separate fixed 256 raw-triplet prefix",
              "pairs": protocol["pairs"], "seeds": protocol["seeds"],
              "trials_per_policy": protocol["pair_seed_trials"], "total_policy_rows": len(scored),
              "groups": groups, "paired": pairwise,
              "work": {
                  policy: {
                      "trials": len([r for r in predictions if r["policy"] == policy]),
                      "raw_draws_median": float(np.median([int(r["raw_draws"]) for r in predictions
                                                            if r["policy"] == policy])),
                      "raw_draws_total": sum(int(r["raw_draws"]) for r in predictions
                                              if r["policy"] == policy),
                      "fit_attempts_total": sum(int(r["fit_attempts"]) for r in predictions
                                                 if r["policy"] == policy),
                      "valid_poses_total": sum(int(r["valid_poses"]) for r in predictions
                                                if r["policy"] == policy),
                      "finalists_total": sum(int(r["finalist_count"]) for r in predictions
                                              if r["policy"] == policy),
                  }
                  for policy in POLICIES
              },
              "raw_prefix_work": {
                  kind: {"trials": sum(row["kind"] == kind for row in candidate_index),
                         "accepted_fit_attempts": sum(int(row["fit_attempts"]) for row in candidate_index
                                                       if row["kind"] == kind),
                         "valid_poses": sum(int(row["count"]) for row in candidate_index
                                            if row["kind"] == kind)}
                  for kind in ("rawprefix_screened", "rawprefix_unscreened")
              }}
    support = _support_analysis(args.features, args.roster, references, args.overlaps, root)
    timed = _timed_screening_diagnostics(args.timed_predictions, references, support["details"])
    report["correspondence_support"] = support["by_scene"]
    report["timed_screening_diagnostics"] = timed
    write_json(root / "report.json", report)
    write_json(root / "score_manifest.json", {
        "labels_sha256": digest(labels_path),
        "predictions_sha256": digest(root / "predictions.csv.gz"),
        "candidate_poses_sha256": digest(root / "candidate_poses.npz"),
        "finalist_poses_sha256": digest(root / "finalist_poses.npz"),
        "scored_predictions_sha256": digest(output_rows),
        "correspondence_support_sha256": digest(root / "correspondence_support.csv"),
        "features_sha256": protocol["test_features_sha256"],
        "timed_predictions_sha256": digest(args.timed_predictions),
        "overlaps_sha256": digest(args.overlaps),
        "report_sha256": digest(root / "report.json"),
    })
    print(f"Scored {len(scored)} frozen label-blind policy rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("predict", help="Create label-blind fixed-cap predictions.")
    run.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    run.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    run.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    run.add_argument("--native-library", type=Path, default=Path(".cache/deadline_native/rigid_batch.dll"))
    run.add_argument("--cpu", type=int)
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    evaluate = sub.add_parser("score", help="Score saved predictions after label-blind prediction.")
    evaluate.add_argument("--directory", type=Path, default=DEFAULT_OUTPUT)
    evaluate.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    evaluate.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    evaluate.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    evaluate.add_argument("--overlaps", type=Path, default=Path("results/blind_fcgf/overlaps.csv"))
    evaluate.add_argument("--timed-predictions", type=Path,
                          default=Path("results/blind_fcgf/predictions.csv.gz"))
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
