"""Prepare the published ETH registration pairs and shared FPFH features."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fragment_benchmark import reference_poses
from .fragment_data import fragment_member
from .unseen_scenes import (
    FEATURE_MAX_NN,
    FEATURE_RADIUS,
    NORMAL_MAX_NN,
    NORMAL_RADIUS,
    VOXEL_SIZE,
    _open3d,
)


ARCHIVE_URL = "https://share.phys.ethz.ch/~gsg/3DSmoothNet/data/ETH.rar"
DATASET_URL = "https://projects.asl.ethz.ch/datasets/laser-registration/"
BENCHMARK_REVISION = "278a4be8c5c9f19f8b113d9e8478a08f66666eaa"
CONVENTION_URL = (
    f"https://github.com/zgojcic/3DSmoothNet/blob/{BENCHMARK_REVISION}"
    "/evaluation/register2Fragments.m"
)
SCENES = ("gazebo_summer", "gazebo_winter", "wood_autumn", "wood_summer")
ARCHIVE_SCENE_NAMES = {"wood_autmn": "wood_autumn"}
KEY_FIELDS = ("scene", "source", "target")
TRANSFORM_FIELDS = tuple(f"t{row}{col}" for row in range(4) for col in range(4))


def file_sha256(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha256(digests):
    """Hash the sorted file manifest as '<sha256>  <relative path>\n' records."""
    manifest = "".join(f"{digest}  {path}\n" for path, digest in sorted(digests.items()))
    return sha256(manifest.encode("utf-8")).hexdigest()


def read_benchmark(dataset):
    logs = sorted(dataset.rglob("gt.log"))
    sequence_logs = {ARCHIVE_SCENE_NAMES.get(path.parent.name, path.parent.name): path for path in logs}
    if len(logs) != len(SCENES) or set(sequence_logs) != set(SCENES):
        found = ", ".join(path.parent.name for path in logs)
        raise ValueError(f"Expected the four published ETH sequences, found {found or 'none'}")

    labels = []
    clouds = {}
    for scene, path in sorted(sequence_logs.items()):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines or len(lines) % 5:
            raise ValueError(f"Invalid five-line transform records in {path}")
        records = [lines[start : start + 5] for start in range(0, len(lines), 5)]
        for source, target, pose in reference_poses(records):
            transform = np.eye(4)
            transform[:3, :3] = pose.rotation
            transform[:3, 3] = pose.translation
            labels.append(((scene, source, target), tuple(transform.flat)))
            for fragment in (source, target):
                clouds[scene, fragment] = path.parent / f"Hokuyo_{fragment}.ply"
    missing = [path for path in clouds.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing benchmark scan: {missing[0]}")
    raw_log_digests = {path.relative_to(dataset).as_posix(): file_sha256(path) for path in logs}
    return sorted(labels), clouds, raw_log_digests


def write_features(o3d, cloud_path, feature_path):
    loaded = o3d.io.read_point_cloud(str(cloud_path))
    points = np.asarray(loaded.points)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(f"Invalid scan coordinates in {cloud_path}")
    # Start from XYZ only so any normals in a PLY cannot orient the estimated normals.
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    downsampled = cloud.voxel_down_sample(VOXEL_SIZE)
    downsampled.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS, max_nn=NORMAL_MAX_NN))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        downsampled,
        o3d.geometry.KDTreeSearchParamHybrid(radius=FEATURE_RADIUS, max_nn=FEATURE_MAX_NN))
    xyz = np.asarray(downsampled.points, dtype=np.float32)
    feature = np.asarray(fpfh.data).T.astype(np.float32)
    if len(xyz) < 3 or feature.shape != (len(xyz), 33) or not np.isfinite(feature).all():
        raise ValueError(f"Invalid FPFH features for {cloud_path}")
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(feature_path, xyz=xyz, feature=feature)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def build_inputs(archive, dataset, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    archive_digest = file_sha256(archive)
    labels, clouds, raw_log_digests = read_benchmark(dataset)
    o3d = _open3d()
    pair_counts = Counter(scene for (scene, _, _), _ in labels)
    scan_counts = Counter(scene for scene, _ in clouds)
    for scene in SCENES:
        print(f"{scene}: {pair_counts[scene]} published pairs, {scan_counts[scene]} referenced scans", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="eth-inputs-", dir=output.parent) as temporary:
        staging = Path(temporary) / "inputs"
        staging.mkdir()
        feature_digests = {}
        for index, ((scene, fragment), cloud_path) in enumerate(sorted(clouds.items()), 1):
            member = fragment_member(scene, fragment)
            feature_path = staging / "features" / member
            write_features(o3d, cloud_path, feature_path)
            feature_digests[member] = file_sha256(feature_path)
            if index % 25 == 0 or index == len(clouds):
                print(f"FPFH: {index}/{len(clouds)} scans", flush=True)

        roster = staging / "roster.csv"
        label_file = staging / "labels.csv"
        write_csv(roster, KEY_FIELDS, (key for key, _ in labels))
        write_csv(label_file, (*KEY_FIELDS, *TRANSFORM_FIELDS), ((*key, *matrix) for key, matrix in labels))
        provenance = {
            "dataset": "ETH Laser Registration Dataset, 3DSmoothNet benchmark subset",
            "dataset_url": DATASET_URL,
            "archive_url": ARCHIVE_URL,
            "archive_sha256": archive_digest,
            "archive_bytes": archive.stat().st_size,
            "pair_selection": "All published gt.log pair IDs, sorted by sequence/source/target",
            "pairs": dict(pair_counts),
            "scans": dict(scan_counts),
            "sites": {"gazebo": list(SCENES[:2]), "wood": list(SCENES[2:])},
            "published_reference_convention_url": CONVENTION_URL,
            "label_convention": "Row-major 4x4 transforms mapping source XYZ to target XYZ in metres",
            "reference_logs_sha256": raw_log_digests,
            "reference_logs_manifest_sha256": manifest_sha256(raw_log_digests),
            "roster_sha256": file_sha256(roster),
            "labels_sha256": file_sha256(label_file),
            "feature_parameters": {
                "descriptor": "FPFH",
                "feature_dimensions": 33,
                "open3d_version": o3d.__version__,
                "voxel_m": VOXEL_SIZE,
                "normal_radius_m": NORMAL_RADIUS,
                "normal_max_neighbors": NORMAL_MAX_NN,
                "feature_radius_m": FEATURE_RADIUS,
                "feature_max_neighbors": FEATURE_MAX_NN,
            },
            "feature_files_sha256": feature_digests,
            "feature_manifest_sha256": manifest_sha256(feature_digests),
        }
        (staging / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staging.rename(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/eth-blind/ETH.rar"))
    parser.add_argument("--dataset", type=Path, default=Path("data/eth-blind/raw"))
    parser.add_argument("--output", type=Path, default=Path(".cache/blind/eth"))
    args = parser.parse_args()
    build_inputs(args.archive, args.dataset, args.output)


if __name__ == "__main__":
    main()
