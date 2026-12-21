#!/usr/bin/env python3
"""
CPU-only regression tests for the lifting / matching fixes.

Run:  python tests/test_lifting_cpu.py [--scene data/lerf/ramen]

1. project_points_to_camera agrees with an independent pinhole projection
   computed straight from COLMAP intrinsics/extrinsics (real scene if given).
2. Vectorized ID voting and cross-view matching reproduce the baseline
   implementation (loaded from the `baseline-icpr` git tag) on synthetic data.
3. build_label_map is independent of mask order (small masks stay on top).
"""
import argparse
import importlib.util
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from segmentation.feature_field_dataset import FeatureFieldViewData, build_label_map  # noqa: E402
from utils import feature_lifting as fl  # noqa: E402
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2  # noqa: E402

torch.manual_seed(0)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def make_camera(R, T, fovx, fovy, width, height, name, with_matrices=True):
    """CPU stand-in for scene.cameras.Camera (same matrix construction)."""
    cam = SimpleNamespace(R=R, T=T, FoVx=fovx, FoVy=fovy, image_width=width, image_height=height,
                          image_name=name, znear=0.01, zfar=100.0)
    world_view = torch.tensor(getWorld2View2(R, T)).transpose(0, 1)
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1)
    if with_matrices:
        cam.world_view_transform = world_view
        cam.full_proj_transform = world_view @ proj
    cam.camera_center = world_view.inverse()[3, :3]
    return cam


def look_at_camera(center, target, width, height, fov_deg, name):
    """Build a 3DGS-convention camera at `center` looking at `target` (+Z forward, y down)."""
    center = np.asarray(center, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - center
    forward /= np.linalg.norm(forward)
    up_hint = np.array([0.0, -1.0, 0.0]) if abs(forward[1]) < 0.95 else np.array([0.0, 0.0, 1.0])
    right = np.cross(up_hint, forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    w2c_rot = np.stack([right, down, forward], axis=0)  # rows = camera axes in world
    T = -w2c_rot @ center
    R = w2c_rot.T  # 3DGS stores the transpose
    fov = math.radians(fov_deg)
    return make_camera(R, T, fov, 2 * math.atan(math.tan(fov / 2) * height / width), width, height, name)


def load_baseline_module():
    try:
        source = subprocess.check_output(
            ["git", "show", "baseline-icpr:utils/feature_lifting.py"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode()
    except Exception:
        return None
    tmp = Path(tempfile.mkdtemp()) / "baseline_feature_lifting.py"
    tmp.write_text(source)
    spec = importlib.util.spec_from_file_location("baseline_feature_lifting", tmp)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The baseline hard-codes .cuda(); run it on CPU with the *fixed* projection and
    # weights so that only the voting / matching logic is compared.
    module.project_points_to_camera = fl.project_points_to_camera
    module.compute_visibility_weights = fl.compute_visibility_weights
    module.compute_mask_lifting_weights = fl.compute_mask_lifting_weights
    module.build_projection_depth_buffer = fl.build_projection_depth_buffer
    module.apply_zbuffer_visibility = fl.apply_zbuffer_visibility
    module._sample_mask_region_features = fl._sample_mask_region_features
    module._sample_mask_region_ids = fl._sample_mask_region_ids
    return module


# ----------------------------------------------------------------------------
# 1. Projection
# ----------------------------------------------------------------------------
def reference_pixels(points, qvec, tvec, fx, fy, cx, cy):
    from scene.colmap_loader import qvec2rotmat
    w2c = qvec2rotmat(qvec)
    cam = points @ w2c.T + tvec
    z = cam[:, 2]
    u = fx * cam[:, 0] / z + cx - 0.5  # COLMAP pixel centers are at +0.5
    v = fy * cam[:, 1] / z + cy - 0.5
    return u, v, z


def test_projection_matches_colmap(scene_dir=None):
    if scene_dir is not None and (Path(scene_dir) / "sparse/0/images.bin").exists():
        from scene.colmap_loader import (qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary,
                                         read_points3D_binary)
        extr = read_extrinsics_binary(f"{scene_dir}/sparse/0/images.bin")
        intr = read_intrinsics_binary(f"{scene_dir}/sparse/0/cameras.bin")
        xyz, _, _ = read_points3D_binary(f"{scene_dir}/sparse/0/points3D.bin")
        keys = sorted(extr.keys())[:: max(1, len(extr) // 10)]
        views = []
        for k in keys:
            e = extr[k]
            c = intr[e.camera_id]
            fx = c.params[0]
            fy = c.params[1] if c.model in ("PINHOLE", "OPENCV", "FULL_OPENCV") else c.params[0]
            cx, cy = (c.params[2], c.params[3]) if c.model in ("PINHOLE", "OPENCV", "FULL_OPENCV") else (c.params[1], c.params[2])
            views.append((e.qvec, np.asarray(e.tvec), fx, fy, cx, cy, c.width, c.height, e.name,
                          np.transpose(qvec2rotmat(e.qvec))))
        source = f"COLMAP {scene_dir} ({len(views)} views, {len(xyz)} points)"
    else:
        rng = np.random.default_rng(0)
        xyz = rng.normal(size=(5000, 3))
        views = []
        for i in range(6):
            angle = 2 * math.pi * i / 6
            cam = look_at_camera([4 * math.cos(angle), 0.5, 4 * math.sin(angle)], [0, 0, 0], 640, 480, 60, f"v{i}")
            w2c = cam.R.T
            from scene.colmap_loader import rotmat2qvec
            fx = 640 / (2 * math.tan(cam.FoVx / 2))
            fy = 480 / (2 * math.tan(cam.FoVy / 2))
            views.append((rotmat2qvec(w2c), cam.T, fx, fy, 320.0, 240.0, 640, 480, cam.image_name, cam.R))
        source = "synthetic orbit (6 views)"

    points = torch.tensor(xyz, dtype=torch.float32)
    worst = 0.0
    for qvec, tvec, fx, fy, cx, cy, width, height, name, R in views:
        u_ref, v_ref, z_ref = reference_pixels(np.asarray(xyz, dtype=np.float64), qvec, tvec, fx, fy, cx, cy)
        fovx, fovy = focal2fov(fx, width), focal2fov(fy, height)
        for with_matrices in (True, False):
            cam = make_camera(R, tvec, fovx, fovy, width, height, name, with_matrices=with_matrices)
            ndc, depth, valid = fl.project_points_to_camera(points, cam)
            u = ((ndc[:, 0] + 1.0) * width - 1.0) * 0.5
            v = ((ndc[:, 1] + 1.0) * height - 1.0) * 0.5
            ref_valid = (z_ref > 0.01) & (u_ref >= -0.5) & (u_ref <= width - 0.5) & (v_ref >= -0.5) & (v_ref <= height - 0.5)
            both = valid.numpy() & ref_valid
            assert both.sum() > 0, f"{name}: no jointly visible points"
            # Principal-point offset (3DGS assumes centered cx, cy) is the only allowed difference.
            pp_offset = max(abs(cx - width / 2), abs(cy - height / 2))
            err = np.maximum(np.abs(u.numpy()[both] - u_ref[both]), np.abs(v.numpy()[both] - v_ref[both]))
            assert np.allclose(depth.numpy()[both], z_ref[both], rtol=1e-4, atol=1e-4), f"{name}: depth mismatch"
            assert err.max() <= pp_offset + 0.05, f"{name}: max pixel error {err.max():.3f} > {pp_offset + 0.05:.3f}"
            agree = (valid.numpy() == ref_valid).mean()
            assert agree > 0.995, f"{name}: visibility agreement {agree:.4f}"
            worst = max(worst, float(err.max()))
    print(f"[ok] projection matches independent pinhole model on {source}; worst |err| = {worst:.3f}px "
          f"(bounded by principal-point offset)")


def test_forward_axis():
    cam = look_at_camera([3.0, 1.0, -2.0], [0.0, 0.0, 0.0], 640, 480, 60, "fwd")
    forward = fl.camera_forward_world(cam, torch.device("cpu"))
    expected = torch.tensor([-3.0, -1.0, 2.0])
    expected = expected / expected.norm()
    assert torch.allclose(forward, expected, atol=1e-5), (forward, expected)
    # A single point on the optical axis: depth weight 1 (normalized) * angle weight cos(0)=1.
    pts = torch.tensor([[0.0, 0.0, 0.0]])
    _, depth, valid = fl.project_points_to_camera(pts, cam)
    weights = fl.compute_visibility_weights(pts, cam, depth, valid)
    assert torch.allclose(weights, torch.ones(1), atol=1e-4), weights
    print("[ok] camera forward axis / visibility weights")


# ----------------------------------------------------------------------------
# 2. Voting + matching equivalence with the baseline implementation
# ----------------------------------------------------------------------------
def synthetic_scene(num_views=8, width=96, height=72, num_points=4000, seed=0, surface=False):
    """Several spheres ("objects") seen by an orbit of cameras with per-view masks.

    surface=False: interpenetrating Gaussian blobs; surface=True: points on
    non-overlapping sphere surfaces (radius 0.45), closer to real 3DGS scenes.
    """
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0], [1.2, 0, 0.3], [-1.0, 0.2, -0.4], [0.1, -0.9, 0.8]], dtype=np.float64)
    labels = rng.integers(0, len(centers), size=num_points)
    if surface:
        directions = rng.normal(size=(num_points, 3))
        pts = centers[labels] + 0.45 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    else:
        pts = centers[labels] + rng.normal(scale=0.35, size=(num_points, 3))
    points = torch.tensor(pts, dtype=torch.float32)

    cameras, views = [], {}
    feat_dim = 16
    proto = rng.normal(size=(len(centers), feat_dim))
    for v in range(num_views):
        angle = 2 * math.pi * v / num_views
        cam = look_at_camera([5 * math.cos(angle), 0.8, 5 * math.sin(angle)], [0, 0, 0], width, height, 55, f"frame_{v:03d}")
        cameras.append(cam)
        ndc, depth, valid = fl.project_points_to_camera(points, cam)
        xi, yi = fl.ndc_to_pixel_indices(ndc, width, height)
        # Splat labels with a nearest-depth buffer, dilated, to form per-view masks.
        label_img = np.full((height, width), -1, dtype=np.int64)
        zbuf = np.full((height, width), np.inf)
        for k in np.argsort(depth.numpy()):
            if not valid[k]:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    y, x = int(yi[k]) + dy, int(xi[k]) + dx
                    if 0 <= y < height and 0 <= x < width and depth[k] < zbuf[y, x]:
                        zbuf[y, x] = float(depth[k])
                        label_img[y, x] = labels[k]
        present = [o for o in range(len(centers)) if (label_img == o).any()]
        masks = np.stack([label_img == o for o in present]).astype(bool)
        # Split one object in half in odd views to create fragments.
        if v % 2 == 1 and len(present) > 1:
            m = masks[0]
            cols = np.where(m.any(axis=0))[0]
            mid = (cols.min() + cols.max()) // 2
            left = m.copy(); left[:, mid:] = False
            right = m.copy(); right[:, :mid] = False
            masks = np.concatenate([left[None], right[None], masks[1:]], axis=0)
            present = [present[0], present[0]] + present[1:]
        feats = np.stack([proto[o] + rng.normal(scale=0.15, size=feat_dim) for o in present]).astype(np.float32)
        areas = masks.reshape(len(masks), -1).sum(axis=1)
        views[cam.image_name] = FeatureFieldViewData(
            image_name=cam.image_name, height=height, width=width,
            mask_indices=torch.from_numpy(build_label_map(masks, areas)),
            features=torch.from_numpy(feats), areas=torch.from_numpy(areas.astype(np.int32)),
            bboxes=torch.zeros(len(masks), 4, dtype=torch.int32), edge_map=torch.zeros(height, width),
        )
    return points, cameras, views


def test_voting_and_matching_equivalence():
    baseline = load_baseline_module()
    if baseline is None:
        print("[skip] baseline-icpr tag not available")
        return
    points, cameras, views = synthetic_scene()
    kwargs = dict(
        matching_geometry_sample_points=10_000,
        matching_geometry_max_points_per_mask=512,
        mask_vote_min_count=2,
        mask_vote_min_score_ratio=0.3,
        mask_vote_min_margin=0.05,
    )
    new_feat, new_rel, new_stats, new_ids = fl.lift_feature_field_masks_to_gaussians(points, cameras, views, **kwargs)
    original_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self  # baseline hard-codes .cuda()
    try:
        old_feat, old_rel, old_stats, old_ids = baseline.lift_feature_field_masks_to_gaussians(points, cameras, views, **kwargs)
    finally:
        torch.Tensor.cuda = original_cuda

    assert new_stats["local_to_global_map"] == old_stats["local_to_global_map"], "cross-view matching differs"
    assert new_stats["global_mask_count"] == old_stats["global_mask_count"]
    assert torch.allclose(new_feat.cpu(), old_feat.cpu(), atol=1e-5), "lifted features differ"
    assert torch.allclose(new_rel.cpu(), old_rel.cpu(), atol=1e-5), "reliability weights differ"
    mismatch = (new_ids.cpu() != old_ids.cpu())
    # Only exact vote ties may resolve differently (baseline: first-seen id, new: smaller id).
    assert mismatch.float().mean() < 0.01, f"{mismatch.float().mean():.4f} of IDs differ"
    print(f"[ok] vectorized voting/matching == baseline (global ids={new_stats['global_mask_count']}, "
          f"assigned={(new_ids >= 0).float().mean():.3f}, tie-only diffs={int(mismatch.sum())})")

    # Matching alone, with geometry signatures, on a larger random descriptor set.
    rng = np.random.default_rng(1)
    descriptors, signatures = [], {}
    for v in range(30):
        for m in range(12):
            obj = rng.integers(0, 15)
            feat = torch.tensor(rng.normal(size=8) + obj * 0.4, dtype=torch.float32)
            descriptors.append({"view_idx": v, "local_mask_id": m, "feature": feat})
            if rng.random() < 0.8:
                signatures[(v, m)] = frozenset(int(x) for x in rng.choice(np.arange(obj * 50, obj * 50 + 80), size=20))
    for kw in (dict(), dict(same_view_threshold=0.9), dict(one_to_one_per_view_pair=False, topk_per_mask=0)):
        a = fl.build_cross_view_matching_graph(descriptors, similarity_threshold=0.5, max_view_gap=5,
                                               mask_geometry_signatures=signatures, **kw)
        b = baseline.build_cross_view_matching_graph(descriptors, similarity_threshold=0.5, max_view_gap=5,
                                                     mask_geometry_signatures=signatures, **kw)
        assert a == b, f"matching differs for {kw}"
    print("[ok] vectorized cross-view matching == baseline on 360 random descriptors (3 configs)")


def test_vote_resolution():
    acc = fl.SparseVoteAccumulator(num_ids=10, device=torch.device("cpu"), coalesce_threshold=3)
    acc.add(torch.tensor([0, 0, 1, 2, 2]), torch.tensor([3, 3, 5, 1, 7]), torch.tensor([1.0, 1.0, 0.5, 2.0, 2.0]))
    acc.add(torch.tensor([0, 1]), torch.tensor([4, 5]), torch.tensor([1.5, 0.5]))
    ids, rejected = fl.resolve_mask_id_votes(acc, num_points=4)
    assert ids.tolist() == [3, 5, 1, -1], ids  # point 2 tie -> smaller id; point 3 no votes
    ids, rejected = fl.resolve_mask_id_votes(acc, num_points=4, min_margin=0.1)
    assert ids.tolist() == [3, 5, -1, -1] and rejected == 1, (ids, rejected)
    print("[ok] sparse vote accumulation / resolution")


# ----------------------------------------------------------------------------
# 3. Label map
# ----------------------------------------------------------------------------
def test_label_map_order_independent():
    big = np.zeros((10, 10), bool); big[1:9, 1:9] = True
    small = np.zeros((10, 10), bool); small[3:5, 3:5] = True
    a = build_label_map(np.stack([small, big]))  # baseline would paint `big` over `small`
    b = build_label_map(np.stack([big, small]))
    assert (a == 0).sum() == 4 and (b == 1).sum() == 4, "small mask must stay visible"
    assert ((a == 1) == (b == 0)).all()
    print("[ok] label map independent of mask order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default=None, help="COLMAP scene dir for the projection test")
    args = parser.parse_args()
    test_projection_matches_colmap(args.scene)
    test_forward_axis()
    test_vote_resolution()
    test_label_map_order_independent()
    test_voting_and_matching_equivalence()
    print("all tests passed")
