"""Offline experiment. Hold the draw stream and fit cap fixed across retention policies."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from shomei.certificate import _residual_conflicts
from shomei.deadline_refit import _proposal_block
from shomei.failure_audit import _pose_successes
from shomei.fragment_benchmark import feature_loader, fcgf_predictions, reference_poses
from shomei.fragment_data import pair_records
from shomei.native_batch import FinalistEvidence, NativeBatch, load_native_batch
from shomei.registration import _fit_weighted_rigid, _sample_pool

CAP = 256
POLICIES = {"three": (3, 0), "twelve": (12, 0), "split": (6, 6)}


def compare(kernel, src, dst, alt, pool, conflicts, draws, ref):
    evidence = FinalistEvidence(kernel, src, dst, alt, 0.1)
    result = {}
    counts = None
    for name, (slots, extra) in POLICIES.items():
        scorer = NativeBatch(kernel, src, dst, 0.1)
        scorer.prepare_draws(pool, None, unique=False)
        scorer.prepare_shortlist(slots, alternates=alt, alternate_capacity=extra)
        work = scorer.evaluate_draws(draws, CAP)
        if counts is None:
            counts = work
            result.update(zip(("raw", "fitted", "valid"), counts))
        if counts != work:
            raise RuntimeError("Different proposal prefixes")
        rows = scorer.finalists()
        result[name+"_slots"] = len(rows)
        if not len(rows):
            result.update({name+"_"+key: 0 for key in ("oracle", "forward", "ranked", "refit")})
            continue
        def rank(row):
            return row[14] + 0.75 * evidence.score(row), -row[13]
        best = max(rows, key=rank)
        forward = max(rows, key=lambda r: (r[14], -r[13]))
        final = best
        if best[12] >= 3:
            assigned, weights = evidence.reassign(best)
            if weights is not None:
                r, t, singular = _fit_weighted_rigid(src, assigned, weights[None])
                if singular[0, 1] > 1e-12:
                    scorer.rank_refits(r, t)
                    candidate = scorer.parameters()
                    if rank(candidate) >= rank(best):
                        final = candidate
        # The reference is only used after all selection decisions.
        result[name+"_oracle"] = int(_pose_successes(rows, ref).any())
        result[name+"_forward"], result[name+"_ranked"], result[name+"_refit"] = map(
            int, _pose_successes(np.array([forward, best, final]), ref))
    # An unscreened control uses the same fit cap, soft forward score and native fit.
    raw = NativeBatch(kernel, src, dst, 0.1)
    raw.prepare_ranking(1)
    samples, distinct = _sample_pool(draws, len(pool))
    ids = pool[samples[distinct][:CAP]]
    result["unscreened_fits"] = len(ids)
    valid = raw.evaluate(ids)
    result["unscreened_forward"] = int(bool(valid) and _pose_successes(raw.parameters()[None], ref)[0])
    unscreened = raw.fit_replay(ids)
    screened_indices = _proposal_block(pool, conflicts, draws[:result["raw"]])
    screened = raw.fit_replay(screened_indices)
    if len(screened_indices) != result["fitted"] or len(screened) != result["valid"] or len(unscreened) != valid:
        raise RuntimeError("Replay does not match native fit counts")
    result["unscreened_generated"] = int(_pose_successes(unscreened, ref).any())
    result["screened_generated"] = int(_pose_successes(screened, ref).any())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/paper/fixed_work.csv"))
    args = parser.parse_args()
    metadata = Path("data/overlap-predator/OverlapPredator-8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks")
    draws = {seed: np.random.default_rng(seed).random((32768, 3)) for seed in (42, 43, 44)}
    kernel = load_native_batch(".cache/deadline_native/rigid_batch.dll")
    rows = []
    with ZipFile("data/3DMatch-heldout-full.zip") as archive:
        load = feature_loader(archive, 42, 5000, torch.device("cuda"))
        for _, scene, records in pair_records(metadata, ("3DLoMatch",), "heldout", 0, 42):
            for a, b, ref in reference_poses(records):
                cloud, f = load(scene, a)
                target, g = load(scene, b)
                indices, _, mutual = fcgf_predictions(f[:768], g)
                dst, alt = target[indices[:, 0]], target[indices[:, 1:4]]
                pool = np.flatnonzero(mutual)
                conflicts = _residual_conflicts(cloud[pool], dst[pool], 0.1)
                for seed, stream in draws.items():
                    stats = compare(kernel, cloud[:768], dst, alt, pool, conflicts, stream, ref)
                    rows.append(dict(scene=scene, source=a, target=b, seed=seed, **stats))
            print(scene, len(rows), flush=True)
    if len(rows) != 3768:
        raise ValueError("Expected 1,256 pairs and three seeds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in stats:
        print(key, sum(r[key] for r in rows), np.mean([r[key] for r in rows]))


if __name__ == "__main__":
    main()
