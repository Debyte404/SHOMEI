"""Shared split and pair sampling for the benchmark and its data fetcher."""
import numpy as np


BENCHMARKS = ("3DMatch", "3DLoMatch")
DEVELOPMENT_SCENE = "7-scenes-redkitchen"


def fragment_member(scene, fragment):
    return f"3DMatch/fragments/{scene}/cloud_bin_{fragment}_fcgf.npz"


def pair_records(metadata, benchmarks, split, limit, seed):
    """Yield scene groups with the selected raw five-line pose records."""
    for benchmark in benchmarks:
        logs = sorted((metadata / benchmark).glob("*/gt.log"))
        if not logs:
            raise ValueError(f"No reference logs for {benchmark} in {metadata}")
        for path in logs:
            scene = path.parent.name
            if split == "dev" and scene != DEVELOPMENT_SCENE:
                continue
            if split == "heldout" and scene == DEVELOPMENT_SCENE:
                continue
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            if not lines or len(lines) % 5:
                raise ValueError(f"Invalid five-line transform records in {path}")
            records = [lines[start : start + 5] for start in range(0, len(lines), 5)]
            if limit and len(records) > limit:
                rng = np.random.default_rng(np.random.SeedSequence([seed, *f"{benchmark}/{scene}".encode()]))
                indices = sorted(rng.choice(len(records), size=limit, replace=False))
                records = [records[index] for index in indices]
            yield benchmark, scene, records
