"""Measure CPU certificate cost as the number of tentative pairs grows."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from shomei.benchmark import corruption, scene
from shomei.certificate import certify_residuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    epsilon = 0.10
    rows = []
    for count in (64, 128, 256, 512, 1024):
        elapsed = []
        for seed in range(20):
            rng, source, target, truth = scene(count, seed, epsilon)
            predicted = target[corruption(rng, truth, 0.75, "random")]
            start = perf_counter()
            certify_residuals(source, predicted, epsilon)
            elapsed.append(1000 * (perf_counter() - start))
        rows.append({
            "queries": count,
            "median_ms": float(np.median(elapsed)),
            "p90_ms": float(np.percentile(elapsed, 90)),
        })
    report = dict(platform=platform.platform(), numpy=np.__version__,
                  epsilon_m=epsilon, injected_id_corruption=0.75, seeds=20, timings=rows)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
