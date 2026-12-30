"""Build a low-overlap RGB-D holdout from four real ETH3D SLAM sequences."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .fragment_data import fragment_member


DATASET_URL = "https://www.eth3d.net/slam_datasets"
FORMAT_URL = "https://www.eth3d.net/slam_documentation"
ARCHIVE_BASE = "https://www.eth3d.net/data/slam/datasets"
TRAINING_MANIFEST_URL = (
    "https://huggingface.co/api/datasets/chrischoy/FCGF-3DMatch/revision/"
    "a928e67dfaf7734f7e899835b124d1ddb47dbee6"
)
SCENES = {
    "cables_3": ("Table with cable clutter", "Vicon"),
    "mannequin_1": ("Mannequin reconstruction", "Vicon"),
    "sfm_bench": ("Outdoor bench", "Structure-from-Motion"),
    "sfm_lab_room_1": ("Cluttered laboratory", "Structure-from-Motion"),
}
ANCHORS = 32
FRAME_OFFSETS = np.array([-0.24, -0.12, 0.0, 0.12, 0.24])
MAX_FRAME_OFFSET = 0.06
MAX_POSE_GAP = 0.25
DEPTH_SCALE = 5000.0
DEPTH_RANGE = (0.2, 5.0)
PIXEL_STEP = 2
FUSION_VOXEL = 0.01
MIN_SCAN_POINTS = 768
OVERLAP_RADIUS = 0.03
OVERLAP_RANGE = (0.10, 0.30)
MAX_PAIRS = 120
PAIR_ORDER_SALT = "shomei-eth3d-rgbd-holdout-v1"
KEY_FIELDS = ("scene", "source", "target")
TRANSFORM_FIELDS = tuple(f"t{row}{col}" for row in range(4) for col in range(4))


def digest_manifest(digests):
    manifest = "".join(f"{digest}  {path}\n" for path, digest in sorted(digests.items()))
    return sha256(manifest.encode("utf-8")).hexdigest()


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def records(payload):
    return [line.split() for line in payload.decode("utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def depth_frames(payload):
    rows = records(payload)
    times = np.array([float(row[0]) for row in rows])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid depth frame timestamps")
    return times, [row[1] for row in rows]


def world_poses(payload):
    values = np.array(records(payload), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 8 or len(values) < 2:
        raise ValueError("Expected timestamps, translations and XYZW quaternions in groundtruth.txt")
    if not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("Invalid pose timestamps or values")
    return values[:, 0], values[:, 1:4], Rotation.from_quat(values[:, 4:8])


def associate_poses(depth_times, pose_times, translations, rotations):
    right = np.searchsorted(pose_times, depth_times).clip(1, len(pose_times) - 1)
    left = right - 1
    gap = pose_times[right] - pose_times[left]
    exact = (depth_times == pose_times[left]) | (depth_times == pose_times[right])
    valid = ((depth_times >= pose_times[0]) & (depth_times <= pose_times[-1])
             & (exact | (gap <= MAX_POSE_GAP)))
    times = depth_times[valid]
    pose = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    pose[:, :3, :3] = Slerp(pose_times, rotations)(times).as_matrix()
    pose[:, :3, 3] = np.column_stack([
        np.interp(times, pose_times, component) for component in translations.T
    ])
    return valid, pose


def read_points(payload, intrinsics):
    with Image.open(BytesIO(payload)) as image:
        depth = np.asarray(image)
    if depth.ndim != 2 or depth.dtype.kind not in "ui" or depth.dtype.itemsize < 2:
        raise ValueError("Expected a single-channel 16-bit depth PNG")
    sampled = depth[::PIXEL_STEP, ::PIXEL_STEP]
    z = sampled.astype(np.float64) / DEPTH_SCALE
    rows, cols = np.where((z >= DEPTH_RANGE[0]) & (z <= DEPTH_RANGE[1]))
    z = z[rows, cols]
    fx, fy, cx, cy = intrinsics
    return np.column_stack(((PIXEL_STEP * cols - cx) * z / fx,
                            (PIXEL_STEP * rows - cy) * z / fy, z))


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def voxel_centroids(points):
    cells = np.floor(points / FUSION_VOXEL).astype(np.int32)
    _, inverse, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inverse, weights=axis) for axis in points.T])
    return (sums / count[:, None]).astype("<f4")


def closest_frames(times, targets):
    right = np.searchsorted(times, targets).clip(1, len(times) - 1)
    left = right - 1
    return np.where(targets - times[left] <= times[right] - targets, left, right)


def archive_metadata(path):
    digest = sha256()
    with path.open("rb") as stream:
        for buffer in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(buffer)
    return {
        "url": f"{ARCHIVE_BASE}/{path.name}",
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
    }


def read_sequence(rgbd_path, mono_path):
    raw_digests = {}
    with ZipFile(rgbd_path) as rgbd, ZipFile(mono_path) as mono:
        names = [name for name in rgbd.namelist()
                 if name == "depth.txt" or name.endswith("/depth.txt")]
        if len(names) != 1:
            raise ValueError(f"Expected a single depth.txt in {rgbd_path}")
        prefix = names[0][:-len("depth.txt")]

        def read_member(archive, name):
            payload = archive.read(prefix + name)
            raw_digests[name] = sha256(payload).hexdigest()
            return payload

        depth_times, paths = depth_frames(read_member(rgbd, "depth.txt"))
        pose_times, translations, rotations = world_poses(read_member(mono, "groundtruth.txt"))
        intrinsics, = records(read_member(mono, "calibration.txt"))
        intrinsics = tuple(float(value) for value in intrinsics)
        if len(intrinsics) != 4 or not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0:
            raise ValueError(f"Invalid rectified pinhole intrinsics in {mono_path}")
        valid, poses = associate_poses(depth_times, pose_times, translations, rotations)
        times = depth_times[valid]
        paths = np.asarray(paths)[valid]
        if len(times) < len(FRAME_OFFSETS):
            raise ValueError(f"Insufficient pose-associated depth frames in {rgbd_path}")

        grid = np.linspace(times[0] - FRAME_OFFSETS[0], times[-1] - FRAME_OFFSETS[-1], ANCHORS)
        scans = {}
        frames = {}
        reasons = Counter()
        for fragment, time in enumerate(grid):
            desired = time + FRAME_OFFSETS
            ids = closest_frames(times, desired)
            if np.max(np.abs(times[ids] - desired)) > MAX_FRAME_OFFSET or len(set(ids)) != len(ids):
                reasons["missing_frame_in_window"] += 1
                continue
            center = poses[ids[len(ids) // 2]]
            world_to_local = np.linalg.inv(center)
            points = np.concatenate([
                transform(read_points(read_member(rgbd, paths[index]), intrinsics),
                          world_to_local @ poses[index])
                for index in ids
            ])
            points = voxel_centroids(points) if len(points) else np.empty((0, 3))
            if len(points) < MIN_SCAN_POINTS:
                reasons["insufficient_depth_points"] += 1
                continue
            scans[fragment] = (points, center)
            frames[fragment] = [str(paths[index]) for index in ids]

    metadata = {
        "archives": [archive_metadata(path) for path in (rgbd_path, mono_path)],
        "intrinsics_fx_fy_cx_cy": intrinsics,
        "depth_frames": len(depth_times),
        "pose_associated_depth_frames": int(valid.sum()),
        "depth_frames_outside_pose_span": int(
            np.count_nonzero((depth_times < pose_times[0]) | (depth_times > pose_times[-1]))),
        "depth_frames_rejected_by_pose_gap": int(
            np.count_nonzero(~valid & (depth_times >= pose_times[0]) & (depth_times <= pose_times[-1]))),
        "reference_trajectory_gaps_over_limit_s": [
            [float(start), float(end)] for start, end in zip(pose_times[:-1], pose_times[1:])
            if end - start > MAX_POSE_GAP
        ],
        "eligible_fragments": len(scans),
        "discarded_fragment_anchors": dict(reasons),
        "raw_files_sha256": raw_digests,
        "raw_files_manifest_sha256": digest_manifest(raw_digests),
    }
    return scans, frames, metadata


def select_pairs(scene, scans, frames):
    world = {index: transform(points, pose) for index, (points, pose) in scans.items()}
    trees = {index: cKDTree(points) for index, points in world.items()}
    frame_sets = {index: set(files) for index, files in frames.items()}
    pairs = []
    for source, target in combinations(scans, 2):
        if frame_sets[source] & frame_sets[target]:
            continue
        tree = trees[target]
        points = world[source]
        inside = np.all((points >= tree.mins - OVERLAP_RADIUS) &
                        (points <= tree.maxes + OVERLAP_RADIUS), axis=1)
        if np.mean(inside) < OVERLAP_RANGE[0]:
            continue
        distances, _ = tree.query(points[inside], distance_upper_bound=np.nextafter(OVERLAP_RADIUS, np.inf))
        close = np.count_nonzero(distances <= OVERLAP_RADIUS)
        if OVERLAP_RANGE[0] <= close / len(points) <= OVERLAP_RANGE[1]:
            pairs.append((source, target, int(close), len(points)))

    def pair_order(pair):
        source, target, _, _ = pair
        return sha256(f"{PAIR_ORDER_SALT}/{scene}/{source}/{target}".encode("utf-8")).digest()

    selected = sorted(sorted(pairs, key=pair_order)[:MAX_PAIRS])
    return selected, len(pairs)


def build(archive_dir, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="eth3d-inputs-", dir=output.parent) as temp:
        staging = Path(temp) / "inputs"
        staging.mkdir()
        roster, labels, overlaps = [], [], []
        scene_metadata = {}
        scan_digests = {}
        for scene, (description, reference) in SCENES.items():
            scans, frames, metadata = read_sequence(
                archive_dir / f"{scene}_rgbd.zip", archive_dir / f"{scene}_mono.zip")
            pairs, total = select_pairs(scene, scans, frames)
            if not pairs:
                raise ValueError(f"No eligible low-overlap pairs in {scene}")
            print(f"{scene}: {len(scans)} candidate fragments, {len(pairs)}/{total} pairs", flush=True)
            referenced = sorted({index for pair in pairs for index in pair[:2]})
            for index in referenced:
                member = fragment_member(scene, index)
                scan = staging / "scans" / member
                scan.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(scan, xyz=scans[index][0])
                scan_digests[member] = sha256(scan.read_bytes()).hexdigest()
            for source, target, close, count in pairs:
                key = (scene, source, target)
                target_from_source = np.linalg.inv(scans[target][1]) @ scans[source][1]
                roster.append(key)
                labels.append((*key, *target_from_source.ravel()))
                overlaps.append((*key, close / count, close, count))
            scene_metadata[scene] = {
                **metadata,
                "environment": description,
                "reference_method": reference,
                "available_low_overlap_pairs": total,
                "selected_pairs": len(pairs),
                "selected_fragment_depth_files": {index: frames[index] for index in referenced},
                "selected_fragment_points": {index: len(scans[index][0]) for index in referenced},
            }

        write_csv(staging / "roster.csv", KEY_FIELDS, roster)
        write_csv(staging / "labels.csv", (*KEY_FIELDS, *TRANSFORM_FIELDS), labels)
        write_csv(staging / "overlaps.csv", (*KEY_FIELDS, "overlap", "matched_points", "source_points"), overlaps)
        provenance = {
            "dataset": "Real ETH3D SLAM active-stereo RGB-D",
            "dataset_url": DATASET_URL,
            "format_url": FORMAT_URL,
            "fcgf_published_training_file_index": TRAINING_MANIFEST_URL,
            "frame": "Local optical frame of the actual middle depth timestamp in each fragment",
            "label_convention": "Row-major target-from-source SE(3), translation in metres",
            "point_units": "metres",
            "fragment_parameters": {
                "anchor_count": ANCHORS,
                "anchor_grid": "Uniform in time over the pose-eligible depth span, inset by the frame window",
                "frame_offsets_s": FRAME_OFFSETS.tolist(),
                "frame_tolerance_s": MAX_FRAME_OFFSET,
                "pose_interpolation": "Linear translation and quaternion SLERP without extrapolation",
                "pose_max_bracketing_gap_s": MAX_POSE_GAP,
                "depth_scale": DEPTH_SCALE,
                "depth_range_m": DEPTH_RANGE,
                "pixel_step": PIXEL_STEP,
                "fusion": "Transform each frame into the fragment anchor frame, then take voxel centroids",
                "fusion_voxel_m": FUSION_VOXEL,
                "min_scan_points": MIN_SCAN_POINTS,
            },
            "overlap_definition": "Fraction of saved source points within radius of any saved target point after reference alignment",
            "overlap_radius_m": OVERLAP_RADIUS,
            "eligible_overlap_range_inclusive": OVERLAP_RANGE,
            "pair_selection": {
                "source_order": "Earlier anchor is the source; pairs cannot share any depth frame",
                "max_pairs_per_scene": MAX_PAIRS,
                "cap_order": "Ascending SHA-256 of salt/scene/source/target",
                "salt": PAIR_ORDER_SALT,
            },
            "scenes": scene_metadata,
            "feature_input_files_sha256": scan_digests,
            "feature_input_manifest_sha256": digest_manifest(scan_digests),
            **{f"{stem}_sha256": sha256((staging / f"{stem}.csv").read_bytes()).hexdigest()
               for stem in ("roster", "labels", "overlaps")},
        }
        (staging / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staging.rename(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/fcgf-holdout/eth3d"))
    parser.add_argument("--output", type=Path, default=Path(".cache/fcgf_holdout/inputs"))
    args = parser.parse_args()
    build(args.archives, args.output)


if __name__ == "__main__":
    main()
