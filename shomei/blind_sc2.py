"""Run the official SC2-PCR verifier on shared correspondences on CPU."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from .registration import Pose


SC2_URL = "https://github.com/ZhiChen902/SC2-PCR.git"
SC2_COMMIT = "19961eae0a4789442652bfd681589115dc6f0570"
SC2_CHECKOUT = Path(".cache/blind-sc2-upstream")
SC2_GRID = (2, 5, 10, 20)  # Seed percentages. Upstream 3DLoMatch uses 20%.


def _load_matcher(checkout):
    files = (("utils.SE3", "utils/SE3.py"), ("common", "common.py"), ("SC2_PCR", "SC2_PCR.py"))
    sources = {}
    for name, relative_path in files:
        path = checkout / relative_path
        result = subprocess.run(
            ["git", "-C", str(checkout), "show", f"{SC2_COMMIT}:{relative_path}"],
            capture_output=True, check=True,
        )
        sources[name] = compile(result.stdout, str(path), "exec")

    # Upstream uses absolute imports for its two helpers. Expose the pinned
    # modules only during loading so they cannot shadow unrelated packages.
    previous = {name: sys.modules[name] for name in sources if name in sys.modules}
    try:
        for name, code in sources.items():
            module = ModuleType(name)
            module.__file__ = code.co_filename
            sys.modules[name] = module
            exec(code, module.__dict__)
        return sys.modules["SC2_PCR"].Matcher
    finally:
        for name in sources:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def build_solver(checkout: Path):
    """Load pinned upstream code from a local Git clone and return a solver.

    The settings control the fraction of seed proposals as a percentage. Set
    CPU affinity and Torch thread limits in the benchmark process before use.
    """
    import torch

    matcher_type = _load_matcher(Path(checkout))

    def solve(source: np.ndarray, matched: np.ndarray, epsilon: float, setting: int) -> Pose | None:
        count = len(source)
        if count < 3:
            return None
        if setting not in SC2_GRID:
            raise ValueError(f"Unknown SC2-PCR seed percentage: {setting}")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("SC2-PCR requires a finite, positive distance threshold")

        # Upstream refines at a hardcoded 0.10 m in its 3DMatch branch. Express
        # inputs in those units and return the translation in the input units.
        scale = 0.10 / epsilon
        src = torch.from_numpy(np.ascontiguousarray(source, dtype=np.float32))[None]
        dst = torch.from_numpy(np.ascontiguousarray(matched, dtype=np.float32))[None]
        if scale != 1.0:
            src, dst = src * scale, dst * scale
        matcher = matcher_type(
            inlier_threshold=0.10, d_thre=0.10, nms_radius=0.10, num_iterations=10,
            max_points=count, ratio=max(setting / 100, 1.5 / count),
            k1=min(30, count), k2=min(20, count),
        )
        with torch.inference_mode():
            transform = matcher.SC2_PCR(src, dst)[0].numpy().astype(np.float64)
        if not np.isfinite(transform).all():
            return None
        return Pose(transform[:3, :3], transform[:3, 3] / scale)

    return solve
