"""Regenerate the illustrated poses from recorded fit counts, without replaying clocks."""
import csv
import gzip
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch

from shomei.deadline_refit import bounded_ransac
from shomei.fragment_benchmark import reference_poses, feature_loader, fcgf_predictions
from shomei.fragment_data import pair_records
from shomei.native_batch import NativeBatch, load_native_batch
from shomei.registration import _sample_pool, _score_triplets, pose_errors

METHOD = "native_shortlist_refit_large"
CASES = {
    "hotel": ("sun3d-hotel_umd-maryland_hotel1", 42, 55),
    "loss": ("sun3d-mit_76_studyroom-76-1studyroom2", 8, 34),
}


def main():
    out = Path(".cache/paper")
    out.mkdir(exist_ok=True, parents=True)
    metadata = Path("data/overlap-predator/OverlapPredator-8c78f125fc58d62ad7d149adf1fed43ed54937e4/configs/benchmarks")
    refs = {(scene, a, b): pose for _, scene, rows in pair_records(metadata, ("3DLoMatch",), "heldout", 0, 42)
            for a, b, pose in reference_poses(rows)}
    with gzip.open("results/review_768/pairs.csv.gz", "rt") as stream:
        trials = {(r["scene"], int(r["source"]), int(r["target"]), r["method"]): r
                  for r in csv.DictReader(stream) if r["seed"] == "42"}
    kernel = load_native_batch(".cache/deadline_native/rigid_batch.dll")
    draws = np.random.default_rng(42).random((32768, 3))
    with ZipFile("data/3DMatch-heldout-full.zip") as archive:
        load = feature_loader(archive, 42, 5000, torch.device("cuda"))
        for name, key in CASES.items():
            scene, a, b = key
            cloud, f = load(scene, a)
            target, g = load(scene, b)
            src = cloud[:768]
            ids, _, mutual = fcgf_predictions(f[:768], g)
            pool = np.flatnonzero(mutual)
            dst = target[ids[:, 0]]
            control = trials[key + ("mutual",)]
            measured = trials[key + (METHOD,)]
            samples, unique = _sample_pool(draws[:2048], len(pool))
            base = _score_triplets(src, dst, .1, pool[samples[unique][:int(control["scored_hypotheses"])]])
            batch = NativeBatch(kernel, src, dst, .1)
            batch.prepare_draws(pool, None, unique=False)
            stop, fits, valid = batch.evaluate_draws(draws, int(measured["fitted_hypotheses"]))
            assert valid == int(measured["scored_hypotheses"])
            split = bounded_ransac(src, dst, .1, pool, draws[:stop], sampler=METHOD,
                                   native_kernel=kernel, budget_ms=1000,
                                   match_evidence=(src, dst, target[ids[:, 1:4]])).fit
            for result, row in ((base, control), (split, measured)):
                error = pose_errors(result.pose, refs[key])
                print(name, row["method"], np.round(error, 4), int(result.inliers.sum()),
                      np.allclose(error, [float(row["rotation_error_deg"]), float(row["translation_error_m"])], atol=1e-6))
                np.testing.assert_allclose(error, [float(row["rotation_error_deg"]), float(row["translation_error_m"])],
                                           atol=1e-6, rtol=0)
            np.savez(out / (name + ".npz"), target=target, raw=cloud, mutual=base.pose.apply(cloud),
                     split=split.pose.apply(cloud), reference=refs[key].apply(cloud))


if __name__ == "__main__":
    main()
