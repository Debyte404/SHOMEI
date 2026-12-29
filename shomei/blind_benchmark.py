"""Calibrate CPU verification budgets on development data and emit label-free test poses."""
import argparse
import csv
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns
from zipfile import ZipFile

KEY = ("scene", "source", "target")
POSE = tuple(f"t{i}{j}" for i in range(3) for j in range(4))
FIELDS = (*KEY, "seed", "budget_ms", "method", "setting", "verify_ns", "match_ns",
          "queries", "pool", "status", *POSE)
BUDGETS = (2.9, 10, 30)
TEST_SEEDS = (42, 43, 44)
DEV_SEEDS = (45, 46)
EPSILON = 0.10
GRIDS = {
    "shomei": (350, 750, 1250, 1750),  # Tail margins in microseconds
    "shomei_forward": (350, 750, 1250, 1750),
    "open3d_ransac": (64, 256, 1024, 4096, 16384),  # Iteration caps
    "open3d_ransac_all": (64, 256, 1024, 4096, 16384),
    "open3d_fgr": (4, 16, 64),  # Iteration caps
    "sc2_pcr": (2, 5, 10, 20),  # Seed selection percent (20 is stock)
}
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
NATIVE = Path(".cache/deadline_native/rigid_batch.dll")


def digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    if path.suffix == ".gz":
        import io
        with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as archive:
            with io.TextIOWrapper(archive, encoding="utf-8", newline="") as stream:
                save_rows(stream, fields, rows)
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            save_rows(stream, fields, rows)


def save_rows(stream, fields, rows):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


def key(row):
    return row["scene"], int(row["source"]), int(row["target"])


def task_order(roster):
    cases = sorted(map(key, roster))
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Require a nonempty roster with distinct pairs")
    random.Random(20261229).shuffle(cases)
    return cases


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def prep_dev(args):
    from collections import defaultdict
    import numpy as np
    from .unseen_scenes import _load_matrix, _relative_pose
    source = Path("results/unseen_scenes/selected_pairs.csv")
    groups = defaultdict(list)
    for case in sorted(map(key, read_csv(source))):
        groups[case[0]].append(case)
    rng = random.Random(20261228)
    rows, labels, matrices = [], [], {}
    with ZipFile("data/predator-data.zip") as archive:
        for group in groups.values():
            for scene, left, right in sorted(rng.sample(group, 16)):
                for fragment in (left, right):
                    if (scene, fragment) not in matrices:
                        matrices[scene, fragment] = _load_matrix(archive, scene, fragment)
                pose = _relative_pose(matrices[scene, left], matrices[scene, right])
                row = dict(zip(KEY, (scene, left, right)))
                rows.append(row)
                labels.append({**row, **dict(zip(POSE, np.column_stack((pose.rotation, pose.translation)).ravel()))})
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "roster.csv", KEY, rows)
    write_csv(args.output / "labels.csv", (*KEY, *POSE), labels)


class Runner:
    def __init__(self, args):
        for name in THREAD_VARS:
            os.environ[name] = "1"
        import psutil
        process = psutil.Process()
        cpu = process.cpu_affinity()[0] if args.cpu is None else args.cpu
        process.cpu_affinity([cpu])
        if process.cpu_affinity() != [cpu]:
            raise RuntimeError("Failed to pin the benchmark to one logical CPU")

        import numpy as np
        import open3d as o3d
        import torch
        from .blind_sc2 import build_solver
        from .deadline_refit import bounded_ransac
        from .external_baseline import _cloud, _correspondences
        from .fragment_benchmark import fcgf_predictions, feature_loader
        from .native_batch import load_native_batch
        from .registration import Pose
        from .unseen_scenes import _DirArchive

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.o3d, self.np, self.pose = o3d, np, Pose
        self.cloud, self.correspondences = _cloud, _correspondences
        self.bounded = bounded_ransac
        self.kernel = load_native_batch(args.native_library)
        self.sc2 = build_solver(args.sc2_checkout)
        self.predict = fcgf_predictions
        self.load = feature_loader(_DirArchive(args.features), 42, 5000, torch.device("cpu"))
        self.draws = {seed: np.random.default_rng(seed).random((32768, 3)) for seed in (*DEV_SEEDS, *TEST_SEEDS)}
        self.hardware = {"cpu_affinity": [cpu], "torch": str(torch.__version__),
                         "numpy": np.__version__, "open3d": o3d.__version__,
                         "threads": dict.fromkeys(THREAD_VARS, "1"),
                         "processor": os.environ.get("PROCESSOR_IDENTIFIER")}
        self.code = {path.name: digest(path) for path in (
            Path(__file__), Path(__file__).with_name("blind_sc2.py"),
            Path(__file__).with_name("deadline_refit.py"), Path(__file__).with_name("fragment_benchmark.py"),
            Path(__file__).with_name("external_baseline.py"), Path(__file__).with_name("native_batch.py"),
            *(Path(__file__).with_name(name) for name in (
                "__init__.py", "registration.py", "certificate.py", "fragment_data.py",
                "fragment_report.py", "unseen_scenes.py", "adaptive_ransac.py",
            )),
            Path(__file__).with_name("native") / "rigid_batch.c",
            args.native_library, args.sc2_checkout / "SC2_PCR.py", args.sc2_checkout / "common.py",
            args.sc2_checkout / "utils" / "SE3.py", Path("scripts/verify_blind_benchmark.py"),
        )}
        gc.collect()
        gc.disable()

    def matches(self, case):
        scene, left, right = case
        source, source_features = self.load(scene, left)
        target, target_features = self.load(scene, right)
        if min(len(source), len(target)) < 4:
            raise ValueError(f"Fewer than four feature points in {case}")
        start = perf_counter_ns()
        ids, _, mutual = self.predict(source_features[:768], target_features)
        result = source[:768], target[ids[:, 0]], self.np.flatnonzero(mutual), target[ids[:, 1:4]]
        return result, perf_counter_ns() - start

    def solve(self, match, seed, budget, method, setting):
        points, paired, pool, alternatives = match
        start = perf_counter_ns()
        if method.startswith("shomei"):
            sampler = "native_shortlist_refit_large" if method == "shomei" else "native_stream_768"
            pose = self.bounded(points, paired, EPSILON, pool, self.draws[seed], sampler=sampler,
                                budget_ms=budget, tail_margin_ms=setting / 1000,
                                native_kernel=self.kernel, match_evidence=match[:2] + (alternatives,)).fit.pose
        elif method == "sc2_pcr":
            pose = self.sc2(points, paired, EPSILON, setting)
        else:
            pose = self.open3d_pose(points, paired, pool, seed, method, setting)
        elapsed = perf_counter_ns() - start
        if pose is None:
            return elapsed, "no_pose", {}
        transform = self.np.column_stack((pose.rotation, pose.translation))
        if not self.np.isfinite(transform).all():
            return elapsed, "invalid", {}
        return elapsed, "pose", dict(zip(POSE, transform.ravel()))

    def open3d_pose(self, points, paired, pool, seed, method, setting):
        reg = self.o3d.pipelines.registration
        # The pooled variants use the shared reciprocal match indices.
        if method == "open3d_ransac_all":
            pool = self.np.arange(len(points))
        if len(pool) < 3:
            return None
        source = self.cloud(points[pool])
        target = self.cloud(paired[pool])
        correspondences = self.correspondences(len(pool))
        self.o3d.utility.random.seed(seed)
        if method == "open3d_fgr":
            options = reg.FastGlobalRegistrationOption(maximum_correspondence_distance=EPSILON,
                                                       iteration_number=setting)
            fit = reg.registration_fgr_based_on_correspondence(source, target, correspondences, options)
        else:
            fit = reg.registration_ransac_based_on_correspondence(
                source, target, correspondences, EPSILON, reg.TransformationEstimationPointToPoint(False),
                3, [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9)],
                reg.RANSACConvergenceCriteria(max_iteration=setting, confidence=0.999))
        if not len(fit.correspondence_set):
            return None
        transform = self.np.asarray(fit.transformation)
        return self.pose(transform[:3, :3], transform[:3, 3])

    def warmup(self):
        rng = self.np.random.default_rng(19)
        points = rng.normal(size=(768, 3))
        paired = rng.normal(size=points.shape)
        paired[:100] = points[:100] + [0.1, 0.2, 0.3]
        match = points, paired, self.np.arange(128), self.np.stack((paired, paired, paired), axis=1)
        for _ in range(3):
            for method, grid in GRIDS.items():
                self.solve(match, TEST_SEEDS[0], BUDGETS[0], method, grid[len(grid) // 2])

    def collect(self, cases, seeds, settings):
        rows = []
        for index, case in enumerate(cases):
            match, match_ns = self.matches(case)
            trials = [(seed, budget, method, setting) for seed in seeds
                      for budget in BUDGETS for method, options in settings[str(budget)].items()
                      for setting in options]
            random.Random(20261229 + index).shuffle(trials)
            for seed, budget, method, setting in trials:
                elapsed, status, transform = self.solve(match, seed, budget, method, setting)
                rows.append({**dict(zip(KEY, case)), "seed": seed, "budget_ms": budget, "method": method,
                             "setting": setting, "verify_ns": elapsed, "match_ns": match_ns,
                             "queries": len(match[0]), "pool": len(match[2]), "status": status, **transform})
            if (index + 1) % 40 == 0 or index + 1 == len(cases):
                print(f"{index + 1}/{len(cases)} pairs, {len(rows)} trials", flush=True)
        return rows


def feature_digest(root, cases):
    from .fragment_data import fragment_member
    files = sorted({fragment_member(scene, fragment) for scene, left, right in cases for fragment in (left, right)})
    hashes = {path: digest(root / path) for path in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def run(args):
    from scripts.verify_blind_benchmark import pick_settings
    cases = task_order(read_csv(args.roster))
    if args.mode == "predict":
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        if digest(args.roster) != lock["test_roster"] or feature_digest(args.features, cases) != lock["test_features"]:
            raise ValueError("Test inputs differ from the locked inputs")
        settings = {budget: {method: [setting] for method, setting in options.items()}
                    for budget, options in lock["settings"].items()}
        seeds = TEST_SEEDS
    else:
        settings = {str(budget): GRIDS for budget in BUDGETS}
        seeds = DEV_SEEDS
    runner = Runner(args)
    if args.mode == "predict" and (runner.hardware != lock["hardware"] or runner.code != lock["code"]):
        raise ValueError("Environment or solver changed since calibration")
    runner.warmup()
    rows = runner.collect(cases, seeds, settings)
    gc.enable()
    args.output.mkdir(parents=True, exist_ok=False)
    prediction = args.output / "predictions.csv.gz"
    write_csv(prediction, FIELDS, rows)
    if args.mode == "calibrate":
        choice, table = pick_settings(rows, read_csv(args.labels))
        write_json(args.output / "calibration.json", {"settings": choice, "grid_results": table,
                   "code": runner.code, "hardware": runner.hardware, "dev_predictions": digest(prediction),
                   "dev_roster": digest(args.roster), "dev_labels": digest(args.labels),
                   "dev_features": feature_digest(args.features, cases)})
    else:
        write_json(args.output / "prediction_manifest.json", {"predictions": digest(prediction),
                   "lock": digest(args.lock), "rows": len(rows), "pairs": len(cases)})


def lock_protocol(args):
    protocol = json.loads(args.calibration.read_text(encoding="utf-8"))
    if set(protocol["settings"]) != set(map(str, BUDGETS)):
        raise ValueError("Calibration does not cover all budget targets")
    cases = task_order(read_csv(args.roster))
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    payload = {**protocol, "test_roster": digest(args.roster), "test_seeds": list(TEST_SEEDS),
               "test_features": feature_digest(args.features, cases),
               "test_provenance": digest(args.provenance), "provenance": provenance}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"Protocol lock SHA-256 {digest(args.output)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("prep-dev").add_argument("--output", type=Path, required=True)
    locker = commands.add_parser("lock")
    for name in ("calibration", "roster", "features", "provenance", "output"):
        locker.add_argument(f"--{name}", type=Path, required=True)
    for mode in ("calibrate", "predict"):
        command = commands.add_parser(mode)
        for name in ("roster", "features", "output", "sc2-checkout"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--cpu", type=int)
        command.add_argument("--native-library", type=Path, default=NATIVE)
        command.add_argument("--labels" if mode == "calibrate" else "--lock", type=Path, required=True)
    args = parser.parse_args()
    {"prep-dev": prep_dev, "calibrate": run, "predict": run, "lock": lock_protocol}[args.mode](args)


if __name__ == "__main__":
    main()
