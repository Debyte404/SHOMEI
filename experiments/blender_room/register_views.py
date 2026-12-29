"""Register the two Blender-room views with SHOMEI and draw verification overlays.

Run from the repository root with the project virtual environment:

    .venv/Scripts/python.exe experiments/blender_room/register_views.py \
        --input results/blender_room

The two views are treated as a synthetic two-scan registration problem. We
compute FPFH descriptors on visible-surface clouds, keep the top four target
matches per source query, and solve both the ordinary mutual-neighbor baseline
and SHOMEI's native split-shortlist refit. The exact relative camera pose from
Blender is the reference. Outputs: registration_report.json, overlay boards
and a match-line board.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from shomei.adaptive_ransac import adaptive_ransac
from shomei.deadline_refit import bounded_ransac
from shomei.fragment_benchmark import evaluate_pose
from shomei.native_batch import load_native_batch
from shomei.registration import Pose

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IO = ROOT / "results" / "blender_room"
REGULAR = "C:/Windows/Fonts/segoeui.ttf"
BOLD = "C:/Windows/Fonts/segoeuib.ttf"
CYAN = np.array([0.04, 0.53, 0.70])
ORANGE = np.array([0.94, 0.33, 0.04])


def font(size, bold=False):
    try:
        return ImageFont.truetype(BOLD if bold else REGULAR, size)
    except OSError:
        return ImageFont.load_default()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_IO)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--native-library", type=Path,
                        default=ROOT / ".cache" / "deadline_native" / "rigid_batch.dll")
    parser.add_argument("--voxel", type=float, default=0.04)
    parser.add_argument("--normal-radius", type=float, default=0.10)
    parser.add_argument("--fpfh-radius", type=float, default=0.20)
    parser.add_argument("--queries", type=int, default=768)
    parser.add_argument("--epsilon", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-ms", type=float, default=1000.0)
    return parser.parse_args()


def prepare_cloud(points, voxel, normal_radius):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud = cloud.voxel_down_sample(voxel)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30))
    return cloud


def fpfh_features(cloud, radius):
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=100))
    values = np.asarray(feature.data).T.astype(np.float64)
    values /= np.linalg.norm(values, axis=1, keepdims=True) + 1e-12
    return values


def project_cv(points, K):
    z = points[:, 2]
    safe = np.maximum(z, 1e-9)
    return np.column_stack((K[0, 0] * points[:, 0] / safe + K[0, 2],
                            K[1, 1] * points[:, 1] / safe + K[1, 2])), z


def blur(mask, sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    mask = np.apply_along_axis(lambda a: np.convolve(a, g, "same"), 0, mask)
    return np.apply_along_axis(lambda a: np.convolve(a, g, "same"), 1, mask)


def splat(shape, uv, sigma, strength, alpha_max):
    height, width = shape
    mask = np.zeros((height, width), dtype=np.float64)
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    keep = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    np.add.at(mask, (v[keep], u[keep]), 1.0)
    return np.clip(1.0 - np.exp(-blur(mask, sigma) * strength), 0.0, alpha_max)


def soft_overlay(photo, target_points, source_points, K):
    """Project target (cyan) and aligned source (orange) points into the target view."""
    target_uv, target_z = project_cv(target_points, K)
    source_uv, source_z = project_cv(source_points, K)
    h, w = photo.height, photo.width
    target_uv = target_uv[target_z > 0.1]
    source_uv = source_uv[source_z > 0.1]
    image = np.asarray(photo.convert("RGB"), dtype=np.float64) / 255.0
    # The render is natively 2400 x 1800; scale the dot footprint and opacity
    # compensation with the image so the overlay stays readable at print size.
    scale = w / 1200.0
    for uv, color, sigma, strength, alpha_max in (
            (target_uv, CYAN, 2.3 * scale, 12.0 * scale * scale, 0.55),
            (source_uv, ORANGE, 2.3 * scale, 16.0 * scale * scale, 0.82)):
        mask = splat((h, w), uv, sigma, strength, alpha_max)[..., None]
        image = image * (1.0 - mask) + color * mask
    return Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))


def make_board(title, subtitle, panels, out_path, cols=2, panel_size=(1040, 780)):
    pw, ph = panel_size
    gap, margin, title_h, label_h = 24, 34, 104, 100
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (margin * 2 + cols * pw + gap * (cols - 1),
                                title_h + rows * (ph + label_h) + gap * (rows - 1) + margin),
                       "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 16), title, fill=(18, 34, 48), font=font(36, True))
    draw.text((margin, 64), subtitle, fill=(70, 90, 105), font=font(22))
    for index, (image, label, color) in enumerate(panels):
        col, row = index % cols, index // cols
        x = margin + col * (pw + gap)
        y = title_h + row * (ph + label_h + gap)
        canvas.paste(image.resize((pw, ph), Image.LANCZOS), (x, y))
        lines = label.split("\n")
        yy = y + ph + 14
        for l_index, line in enumerate(lines):
            fnt = font(27 if l_index == 0 else 23, l_index == 0)
            bbox = draw.textbbox((0, 0), line, font=fnt)
            draw.text((x + (pw - (bbox[2] - bbox[0])) / 2, yy), line,
                      fill=color, font=fnt)
            yy += 33
    canvas.save(out_path)
    print("saved", out_path, canvas.size)


def main():
    args = parse_args()
    inp = args.input.resolve()
    out = args.output.resolve() if args.output else inp
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((inp / "scene_meta.json").read_text(encoding="utf-8"))
    K_a = np.array(meta["camera_a"]["K"], dtype=np.float64)
    K_b = np.array(meta["camera_b"]["K"], dtype=np.float64)
    reference = Pose(np.array(meta["reference_pose"]["R"], dtype=np.float64),
                     np.array(meta["reference_pose"]["t"], dtype=np.float64))
    cloud_a = np.load(inp / "cloud_a.npz")
    cloud_b = np.load(inp / "cloud_b.npz")
    raw_a, raw_b = cloud_a["points"], cloud_b["points"]

    pcd_a = prepare_cloud(raw_a, args.voxel, args.normal_radius)
    pcd_b = prepare_cloud(raw_b, args.voxel, args.normal_radius)
    points_a = np.asarray(pcd_a.points)
    points_b = np.asarray(pcd_b.points)
    feats_a = fpfh_features(pcd_a, args.fpfh_radius)
    feats_b = fpfh_features(pcd_b, args.fpfh_radius)

    rng = np.random.default_rng(args.seed)
    query_indices = rng.permutation(len(points_a))[:min(args.queries, len(points_a))]
    query_points = points_a[query_indices]
    similarity = feats_a[query_indices] @ feats_b.T
    top4 = np.argsort(-similarity, axis=1, kind="stable")[:, :4]
    top1 = top4[:, 0]
    confidence = similarity[np.arange(len(query_points)), top1]
    reverse = np.argmax(similarity, axis=0)
    mutual = reverse[top1] == np.arange(len(query_points))
    pool = np.flatnonzero(mutual)
    matched = points_b[top1]
    alternatives = points_b[top4[:, 1:4]]

    reference_matched = query_points @ reference.rotation.T + reference.translation
    residuals_ref = np.linalg.norm(reference_matched - matched, axis=1)
    shortlist_ok = np.any(
        np.linalg.norm(reference_matched[:, None, :] - points_b[top4], axis=2) <= args.epsilon, axis=1)

    kernel = load_native_batch(str(args.native_library))
    draws = np.random.default_rng(args.seed).random((32768, 3))
    methods = {}
    start = perf_counter()
    mutual_fit = adaptive_ransac(query_points, matched, args.epsilon, pool, draws,
                                 sampler="mutual", budget_ms=args.budget_ms,
                                 reserve_ms=min(50.0, args.budget_ms * 0.25)).fit
    methods["mutual"] = {
        "fit": mutual_fit, "elapsed_ms": 1000 * (perf_counter() - start)}
    start = perf_counter()
    split_fit = bounded_ransac(query_points, matched, args.epsilon, pool, draws,
                               sampler="native_shortlist_refit_large",
                               budget_ms=args.budget_ms, tail_margin_ms=min(10.0, args.budget_ms * 0.1),
                               native_kernel=kernel,
                               match_evidence=(query_points, matched, alternatives)).fit
    methods["native_shortlist_refit_large"] = {
        "fit": split_fit, "elapsed_ms": 1000 * (perf_counter() - start)}

    results = {}
    for name, record in methods.items():
        fit = record["fit"]
        metrics = evaluate_pose(fit.pose, reference)
        results[name] = {
            "pose_found": fit.pose is not None,
            "inliers": int(fit.inliers.sum()),
            "fitted_hypotheses": int(fit.fitted_hypotheses),
            "scored_hypotheses": int(fit.scored_hypotheses),
            "elapsed_ms": record["elapsed_ms"],
            **metrics,
        }
        if fit.pose is not None:
            results[name]["rotation"] = fit.pose.rotation.tolist()
            results[name]["translation"] = fit.pose.translation.tolist()
            results[name]["inlier_query_indices"] = np.flatnonzero(fit.inliers).tolist()
        print(name, {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in results[name].items() if k not in ("rotation", "translation", "inlier_query_indices")})

    def relpath(path):
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    report = {
        "input": relpath(inp),
        "width": meta["width"], "height": meta["height"],
        "raw_cloud_points": {"a": len(raw_a), "b": len(raw_b)},
        "downsampled_points": {"a": len(points_a), "b": len(points_b)},
        "settings": {
            "voxel": args.voxel, "normal_radius": args.normal_radius,
            "normal_max_nn": 30, "fpfh_radius": args.fpfh_radius,
            "fpfh_max_nn": 100, "queries": int(len(query_points)),
            "epsilon": args.epsilon, "seed": args.seed,
            "budget_ms": args.budget_ms, "native_library": relpath(args.native_library),
        },
        "matching": {
            "queries": int(len(query_points)),
            "mutual": int(mutual.sum()),
            "mutual_residual_le_epsilon": int((mutual & (residuals_ref <= args.epsilon)).sum()),
            "top1_residual_le_epsilon": int((residuals_ref <= args.epsilon).sum()),
            "top4_contains_reference_le_epsilon": int(shortlist_ok.sum()),
            "median_reference_match_residual_m": float(np.median(residuals_ref)),
        },
        "reference_pose": {"R": reference.rotation.tolist(), "t": reference.translation.tolist()},
        "methods": results,
    }
    (out / "registration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Visual overlays on the real rendered target frame.
    # ------------------------------------------------------------------
    photo_a = Image.open(inp / "view_a.png").convert("RGB")
    photo_b = Image.open(inp / "view_b.png").convert("RGB")

    def filtered_overlay(pose):
        # This display mask uses squared nearest-neighbour distances (m^2).
        # Counts are before image clipping. It is not an inlier/visibility test.
        src_b = points_a @ pose.rotation.T + pose.translation
        tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points_b)))
        keep = np.array([tree.search_knn_vector_3d(p, 1)[2][0] <= 0.075 for p in src_b], dtype=bool)
        src_vis = src_b[keep]
        overlay = soft_overlay(photo_b, points_b, src_vis, K_b)
        return overlay, int(keep.sum())

    reference_overlay, reference_n = filtered_overlay(reference)
    if split_fit.pose is None:
        raise ValueError("No split pose for the SHOMEI illustration")
    estimate_overlay, estimate_n = filtered_overlay(split_fit.pose)
    reference_overlay.save(out / "overlay_reference_b.png")
    estimate_overlay.save(out / "overlay_estimate_b.png")

    est = results["native_shortlist_refit_large"]
    status = "passes" if est["pose_success"] else "fails pose tolerance"
    make_board(
        "Controlled Blender room - two RGB views and SHOMEI rigid registration",
        "Cyan = target cloud (View B); orange = source cloud from View A transformed by the pose. "
        "Reference = exact Blender camera relative pose.",
        [
            (photo_a, f"(a) View A - source RGB\n{meta['width']} x {meta['height']} Cycles render",
             (18, 34, 48)),
            (photo_b, f"(b) View B - target RGB\n{meta['width']} x {meta['height']} Cycles render",
             (18, 34, 48)),
            (reference_overlay,
             f"(c) Reference pose overlay on View B\n{reference_n} source points before clipping", (70, 90, 105)),
            (estimate_overlay,
             f"(d) SHOMEI split shortlist overlay on View B\n"
             f"{est['rotation_error_deg']:.2f}° / {est['translation_error_m']:.3f} m error — {status}",
             (20, 95, 120) if est["pose_success"] else (170, 55, 25)),
        ],
        out / "registration_board.png",
    )

    # ------------------------------------------------------------------
    # What is being tracked: inlier correspondence lines between A and B.
    # ------------------------------------------------------------------
    inlier_idx = np.flatnonzero(split_fit.inliers)
    # Prefer matches on structured objects for the illustration: flat wall or
    # floor patches have ambiguous geometry, so a geometrically valid match can
    # sit anywhere on the plane and makes a confusing line.
    raw_tree_a = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(raw_a)))
    raw_tree_b = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(raw_b)))
    labels_a, labels_b = cloud_a["material"], cloud_b["material"]
    objects_a, objects_b = cloud_a["object_id"], cloud_b["object_id"]

    def nearest_label(point, tree, labels):
        index = tree.search_knn_vector_3d(point, 1)[1][0]
        return str(labels[index])

    flat_materials = {"Warm plaster", "Teal wainscot", "Warm cream trim", "Floor oak", "Geometric rug",
                      "Geometric print"}
    same_object = []
    structured = []
    for idx in inlier_idx:
        ma = nearest_label(query_points[idx], raw_tree_a, labels_a)
        mb = nearest_label(matched[idx], raw_tree_b, labels_b)
        oa = nearest_label(query_points[idx], raw_tree_a, objects_a)
        ob = nearest_label(matched[idx], raw_tree_b, objects_b)
        if ma not in flat_materials and mb not in flat_materials:
            structured.append(int(idx))
            if oa == ob:
                same_object.append(int(idx))
    print("native inliers:", len(inlier_idx), "structured:", len(structured),
          "same object:", len(same_object))
    structured = same_object if len(same_object) >= 10 else structured
    if len(structured) < 10:
        structured = list(map(int, inlier_idx))
    # Alternate distant source locations, keeping both endpoints in frame.
    uv_a, _ = project_cv(query_points, K_a)
    uv_b, _ = project_cv(matched, K_b)
    def in_frame(uv):
        return 0 <= uv[0] < photo_a.width and 0 <= uv[1] < photo_a.height
    structured = [i for i in structured if in_frame(uv_a[i]) and in_frame(uv_b[i])]
    chosen = []
    if structured:
        remaining = list(structured)
        chosen.append(remaining.pop(int(np.argmax(confidence[remaining]))))
        while remaining and len(chosen) < 20:
            last = uv_a[chosen[-1]]
            dists = [np.linalg.norm(uv_a[i] - last) for i in remaining]
            chosen.append(remaining.pop(int(np.argmax(dists))))
    mw, mh, mgap = 1200, 900, 180
    header, footer = 104, 78
    left = photo_a.resize((mw, mh), Image.LANCZOS).convert("RGBA")
    right = photo_b.resize((mw, mh), Image.LANCZOS).convert("RGBA")
    canvas = Image.new("RGB", (mw * 2 + mgap + 60, header + mh + footer), "white")
    canvas.paste(left.convert("RGB"), (30, header))
    canvas.paste(right.convert("RGB"), (30 + mw + mgap, header))
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    green = (86, 230, 125, 240)
    amber = (255, 176, 70, 240)
    for idx in chosen:
        pa = np.array([30 + uv_a[idx, 0] * mw / meta["width"],
                       header + uv_a[idx, 1] * mh / meta["height"]])
        pb = np.array([30 + mw + mgap + uv_b[idx, 0] * mw / meta["width"],
                       header + uv_b[idx, 1] * mh / meta["height"]])
        color = green if residuals_ref[idx] <= args.epsilon else amber
        draw.line([tuple(pa), tuple(pb)], fill=(25, 45, 55, 155), width=7)
        draw.line([tuple(pa), tuple(pb)], fill=color, width=3)
        for point in (pa, pb):
            draw.ellipse((point[0] - 8, point[1] - 8, point[0] + 8, point[1] + 8),
                         fill=color, outline=(255, 255, 255, 235), width=3)
    composed = Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")
    draw = ImageDraw.Draw(composed)
    draw.text((32, 16), "What SHOMEI tracks: inlier feature matches between View A and View B",
              fill=(18, 34, 48), font=font(34, True))
    draw.text((32, 60), f"Showing {len(chosen)} of {len(inlier_idx)} inlier queries from the "
                        f"split-shortlist fit (same-object pairs where available; "
                        f"green = within 8 cm of reference; amber = not).",
              fill=(70, 90, 105), font=font(21))
    draw.text((30, header + mh + 18), "(a) View A - source   |   matched 3D points reprojected into both camera views",
              fill=(18, 34, 48), font=font(23, True))
    draw.text((30 + mw + mgap, header + mh + 18), "(b) View B - target",
              fill=(18, 34, 48), font=font(23, True))
    composed.save(out / "matches_board.png")
    print("saved", out / "matches_board.png")
    print("chosen matches:", len(chosen), "amber:",
          sum(residuals_ref[i] > args.epsilon for i in chosen))

    # Clean two-panel version for the paper (no title/footer; caption carries it).
    pw, ph, pgap = 1200, 900, 180
    clean = Image.new("RGB", (pw * 2 + pgap + 60, ph + 40), "white")
    clean.paste(photo_a.resize((pw, ph), Image.LANCZOS), (30, 20))
    clean.paste(photo_b.resize((pw, ph), Image.LANCZOS), (30 + pw + pgap, 20))
    layer = Image.new("RGBA", clean.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for idx in chosen:
        pa = np.array([30 + uv_a[idx, 0] * pw / meta["width"],
                       20 + uv_a[idx, 1] * ph / meta["height"]])
        pb = np.array([30 + pw + pgap + uv_b[idx, 0] * pw / meta["width"],
                       20 + uv_b[idx, 1] * ph / meta["height"]])
        color = green if residuals_ref[idx] <= args.epsilon else amber
        draw.line([tuple(pa), tuple(pb)], fill=(25, 45, 55, 155), width=7)
        draw.line([tuple(pa), tuple(pb)], fill=color, width=3)
        for point in (pa, pb):
            draw.ellipse((point[0] - 8, point[1] - 8, point[0] + 8, point[1] + 8),
                         fill=color, outline=(255, 255, 255, 235), width=3)
    Image.alpha_composite(clean.convert("RGBA"), layer).convert("RGB").save(out / "matches_clean.png")
    print("saved", out / "matches_clean.png")
    print("overlap points for overlay: reference", reference_n, "estimate", estimate_n)
    diagnostics = {
        "overlay_reference": reference_n, "overlay_estimate": estimate_n,
        "reference_consistent_inliers": int((residuals_ref[inlier_idx] <= args.epsilon).sum()),
        "chosen": len(chosen), "query_indices": chosen,
        "amber": int(sum(residuals_ref[i] > args.epsilon for i in chosen)),
    }
    (out / "projection.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
