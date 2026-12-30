"""Record official FCGF split names and descriptor parity on development fragments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from shomei.fcgf_frozen import CHECKPOINT, FCGF_REVISION, FrozenFCGF, file_sha256


HOLDOUT = ("cables_3", "mannequin_1", "sfm_bench", "sfm_lab_room_1")
DEVELOPMENT_FRAGMENTS = (0, 10, 11, 12, 13)


def split_audit(checkout):
    splits = {}
    for name in ("train", "val", "test"):
        path = f"config/{name}_3dmatch.txt"
        data = subprocess.check_output(["git", "-C", str(checkout), "show", f"{FCGF_REVISION}:{path}"])
        scenes = sorted(filter(None, map(str.strip, data.decode("utf-8").splitlines())))
        normalized = {scene.replace("-", "_").casefold() for scene in scenes}
        if normalized.intersection(HOLDOUT) or any("eth3d" in scene for scene in normalized):
            raise ValueError(f"ETH3D name found in the upstream FCGF {name} split")
        splits[name] = {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "scenes": scenes}
    return splits


def parity(model, folder):
    rows = []
    for fragment in DEVELOPMENT_FRAGMENTS:
        path = folder / f"7-scenes-redkitchen_cloud_bin_{fragment}_fcgf.npz"
        with np.load(path, allow_pickle=False) as saved:
            points, features = model.extract(saved["points"])
            np.testing.assert_array_equal(points, saved["xyz"])
            delta = np.abs(features - saved["feature"])
            error = float(delta.max())
            if error > 1e-6:
                raise ValueError(f"Descriptor parity failed for RedKitchen {fragment}: {error}")
            rows.append({"fragment": fragment, "rows": len(points), "input_sha256": file_sha256(path),
                         "xyz_match": True, "max_abs_error": error, "mean_abs_error": float(delta.mean())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(".cache/fcgf/upstream"))
    parser.add_argument("--checkpoint", type=Path, default=Path(".cache/fcgf") / CHECKPOINT)
    parser.add_argument("--descriptors", type=Path, default=Path("data/sc2-pcr-fcgf-members"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    splits = split_audit(args.checkout)
    model = FrozenFCGF(args.checkpoint, args.device)
    fragments = parity(model, args.descriptors)
    report = {"upstream_revision": FCGF_REVISION, "eth3d_holdout_scenes": list(HOLDOUT),
              "published_3dmatch_splits": splits, "extractor": model.provenance(),
              "redkitchen": fragments, "descriptor_rows": sum(row["rows"] for row in fragments),
              "max_abs_error": max(row["max_abs_error"] for row in fragments)}
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"FCGF parity: {report['descriptor_rows']:,} rows, max error {report['max_abs_error']:.3g}")


if __name__ == "__main__":
    main()
