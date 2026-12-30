"""Extract frozen FCGF descriptors from individual metre-scale scan files."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .fragment_data import fragment_member


CHECKPOINT = "2019-08-16_19-21-47.pth"
CHECKPOINT_REVISION = "a373c872980bdc2795394a56e7c30e27935867de"
CHECKPOINT_URL = f"https://huggingface.co/chrischoy/FCGF/resolve/{CHECKPOINT_REVISION}/{CHECKPOINT}"
CHECKPOINT_SHA256 = "9898057dc98e8e89e7ac50a76063378e868bfb83947ae65682c6ccc8b8e2525f"
FCGF_REVISION = "499813ea35f57d885cbc3458cd74fc57dae860c7"
MINKOWSKI_REVISION = "9f81ae66b33b883cd08ee4f64d08cf633608b118"
VOXEL_M = 0.05
FEATURE_DIM = 32


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def voxelize(xyz):
    """Keep the first input point in each occupied voxel, in input order."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0 or not np.isfinite(xyz).all():
        raise ValueError("Expected a nonempty finite N x 3 array of scan points in metres")
    voxels = np.floor(xyz / VOXEL_M)
    int32 = np.iinfo(np.int32)
    if (voxels < int32.min).any() or (voxels > int32.max).any():
        raise ValueError("Scan coordinates exceed the supported voxel index range")
    voxels = voxels.astype(np.int64)
    _, indices = np.unique(voxels, axis=0, return_index=True)
    indices.sort()
    return xyz[indices], voxels[indices]


def kernel_offsets(size, stride):
    """MinkowskiEngine HYPER_CUBE cross-correlation order, x fastest."""
    center = size // 2 if size % 2 else 0
    axis = range(-center, size - center)
    return np.array([(x, y, z) for z, y, x in product(axis, repeat=3)]) * stride


def kernel_matches(inputs, outputs, size, stride):
    offsets = kernel_offsets(size, stride)
    # Enclose both grids and the full offset halo to prevent packed keys from
    # wrapping between axes, including stride-rounded negative coordinates.
    padding = np.abs(offsets).max(axis=0)
    origin = np.minimum(inputs.min(axis=0), outputs.min(axis=0)) - padding
    high = np.maximum(inputs.max(axis=0), outputs.max(axis=0)) + padding
    shape = high - origin + 1
    if prod(map(int, shape)) > np.iinfo(np.int64).max:
        raise ValueError("Scan spans too wide a grid for sparse coordinate indexing")
    radix = np.array([1, shape[0], shape[0] * shape[1]])
    source_keys = (inputs - origin) @ radix
    order = np.argsort(source_keys)
    source_keys = source_keys[order]
    target_keys = (outputs - origin) @ radix
    for delta in offsets @ radix:
        candidates = target_keys + delta
        positions = np.minimum(np.searchsorted(source_keys, candidates), len(source_keys) - 1)
        targets = np.flatnonzero(source_keys[positions] == candidates)
        yield order[positions[targets]], targets


def tensor_map(matches, device):
    return [(torch.from_numpy(source).to(device), torch.from_numpy(target).to(device))
            for source, target in matches]


def sparse_convolution(features, weights, matches, count):
    result = features.new_zeros((count, weights.shape[2]))
    for weight, (source, target) in zip(weights, matches):
        if source.numel():
            result.index_add_(0, target, features.index_select(0, source) @ weight)
    return result


class FrozenFCGF:
    """PyTorch inference of the original FCGF ResUNetBN2C (MinkowskiEngine grid)."""

    def __init__(self, checkpoint, device):
        checkpoint = Path(checkpoint)
        if file_sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {CHECKPOINT}; get it from {CHECKPOINT_URL}")
        self.device = torch.device(device)
        # This legacy checkpoint stores its config as an EasyDict. Its serialized
        # data is an ordinary mapping, so load that type as an OrderedDict.
        with torch.serialization.safe_globals([(OrderedDict, "easydict.EasyDict")]):
            checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        expected = {"model": "ResUNetBN2C", "voxel_size": VOXEL_M, "conv1_kernel_size": 7,
                    "model_n_out": FEATURE_DIM, "normalize_feature": True}
        if any(config[name] != value for name, value in expected.items()):
            raise ValueError("Unexpected configuration in the frozen FCGF checkpoint")
        self.state = {name: tensor.to(self.device) for name, tensor in checkpoint["state_dict"].items()}

    def convolution(self, name, features, matches, count):
        return sparse_convolution(features, self.state[f"{name}.kernel"], matches, count)

    def norm(self, name, features):
        params = [self.state[f"{name}.bn.{param}"]
                  for param in ("running_mean", "running_var", "weight", "bias")]
        return F.batch_norm(features, *params, training=False)

    def block(self, name, features, matches):
        count = len(features)
        conv1 = self.convolution(f"{name}.conv1", features, matches, count)
        conv1 = self.norm(f"{name}.norm1", conv1).relu()
        conv2 = self.convolution(f"{name}.conv2", conv1, matches, count)
        return (self.norm(f"{name}.norm2", conv2) + features).relu()

    @torch.inference_mode()
    def extract(self, xyz):
        points, voxels = voxelize(xyz)
        coords = [voxels]
        for stride in (2, 4, 8):
            coords.append(np.unique((coords[-1] // stride) * stride, axis=0))
        # The network consumes a constant one per occupied voxel. The first 7^3
        # convolution can multiply a binary occupancy matrix by its kernel.
        occupancy = np.zeros((len(voxels), 343), dtype=np.float32)
        for offset, (_, target) in enumerate(kernel_matches(voxels, voxels, 7, 1)):
            occupancy[target, offset] = 1
        features = torch.from_numpy(occupancy).to(self.device) @ self.state["conv1.kernel"][:, 0, :]
        neighbor_maps = [tensor_map(kernel_matches(grid, grid, 3, 2**level), self.device)
                         for level, grid in enumerate(coords)]
        stride_maps = [tensor_map(kernel_matches(coords[level], coords[level + 1], 3, 2**level), self.device)
                       for level in range(3)]
        skips = []
        for level, grid in enumerate(coords):
            stage = level + 1
            if level:
                features = self.convolution(f"conv{stage}", features, stride_maps[level - 1], len(grid))
            features = self.norm(f"norm{stage}", features)
            features = self.block(f"block{stage}", features, neighbor_maps[level])
            skips.append(features)
        for level in (2, 1, 0):
            stage = level + 2
            # Standard transposed convolution targets the existing encoder map.
            transpose_map = [(target, source) for source, target in stride_maps[level]]
            features = self.convolution(f"conv{stage}_tr", features, transpose_map, len(coords[level]))
            features = self.norm(f"norm{stage}_tr", features)
            features = self.block(f"block{stage}_tr", features, neighbor_maps[level])
            features = torch.cat((features, skips[level]), dim=1)
        features = (features @ self.state["conv1_tr.kernel"]).relu()
        features = features @ self.state["final.kernel"] + self.state["final.bias"]
        descriptors = (features / features.norm(dim=1, keepdim=True)).cpu().numpy()
        if not np.isfinite(descriptors).all():
            raise ValueError("FCGF produced non-finite descriptors")
        return points.astype(np.float32), descriptors

    def provenance(self):
        return {
            "descriptor": "FCGF ResUNetBN2C",
            "checkpoint": CHECKPOINT,
            "checkpoint_url": CHECKPOINT_URL,
            "weights_sha256": CHECKPOINT_SHA256,
            "fcgf_revision": FCGF_REVISION,
            "minkowskiengine_reference_revision": MINKOWSKI_REVISION,
            "code_sha256": file_sha256(Path(__file__)),
            "voxel_m": VOXEL_M,
            "descriptor_dimensions": FEATURE_DIM,
            "preprocessing": "Float64 XYZ in metres, floor(XYZ / voxel_m), first point per occupied voxel, unit occupancy input and L2-normalized descriptors",
            "numeric_backend": f"PyTorch {torch.__version__} on {self.device.type}, float32",
        }


def extract_directory(scan_root, output, checkpoint, device):
    """Run only on individual XYZ files under the canonical fragment layout."""
    paths = sorted(scan_root.glob("3DMatch/fragments/*/cloud_bin_*_fcgf.npz"))
    if not paths:
        raise ValueError(f"No scan NPZs under {scan_root}/3DMatch/fragments")
    if output.exists():
        raise FileExistsError(f"Choose a new feature output directory: {output}")
    model = FrozenFCGF(checkpoint, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    hashes = {}
    with TemporaryDirectory(prefix="fcgf-", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        for index, path in enumerate(paths, 1):
            fragment = int(path.stem.removeprefix("cloud_bin_").removesuffix("_fcgf"))
            member = fragment_member(path.parent.name, fragment)
            if path.relative_to(scan_root).as_posix() != member or fragment < 0:
                raise ValueError(f"Unexpected scan member {path}")
            with np.load(path, allow_pickle=False) as scan:
                xyz, features = model.extract(scan["xyz"])
            target = staging / member
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, xyz=xyz, feature=features)
            hashes[member] = {"scan_sha256": file_sha256(path), "feature_sha256": file_sha256(target),
                              "feature_rows": len(xyz)}
            if index % 10 == 0 or index == len(paths):
                print(f"FCGF: {index}/{len(paths)} scans in {perf_counter() - started:.1f} s", flush=True)
        provenance = {"extractor": model.provenance(), "files": hashes, "seconds": perf_counter() - started}
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8")
        staging.rename(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Official checkpoint: {CHECKPOINT_URL}")
    parser.add_argument("--scan-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path(".cache/fcgf") / CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    extract_directory(args.scan_root, args.output, args.checkpoint, args.device)


if __name__ == "__main__":
    main()
