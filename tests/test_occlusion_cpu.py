"""CPU tests for splatted z-buffer visibility (utils.consensus_grouping).  Run: python tests/test_occlusion_cpu.py"""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "script"))

from utils.object_utils import CpuCamera  # noqa: E402
from utils.consensus_grouping import build_splat_depth_buffer, occluder_radii  # noqa: E402
from utils.feature_lifting import apply_zbuffer_visibility, build_projection_depth_buffer, project_points_to_camera  # noqa: E402


def scene(spacing=0.05):
    """Camera at the origin looking down +z (64x64, 60 deg). A sparse opaque wall at z=2 whose
    centers are ~3 px apart, and a dense back wall at z=4 that it hides completely."""
    cam = CpuCamera(np.eye(3), np.zeros(3), np.deg2rad(60), np.deg2rad(60), 64, 64, "c")
    g = np.arange(-1.5, 1.5, spacing)
    front = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    front = np.concatenate([front, np.full((len(front), 1), 2.0)], 1)
    gb = np.arange(-1.0, 1.0, 0.01)
    back = np.stack(np.meshgrid(gb, gb, indexing="ij"), -1).reshape(-1, 2)
    back = np.concatenate([back, np.full((len(back), 1), 4.0)], 1)
    xyz = torch.tensor(np.concatenate([front, back]), dtype=torch.float32)
    is_back = np.r_[np.zeros(len(front), bool), np.ones(len(back), bool)]
    return cam, xyz, is_back, spacing


def visible(cam, xyz, buf):
    ndc, depth, valid = project_points_to_camera(xyz, cam)
    return apply_zbuffer_visibility(ndc, depth, valid, buf, 64, 64).numpy()


def test_center_buffer_leaks_splat_buffer_occludes():
    cam, xyz, is_back, spacing = scene()
    leaky = visible(cam, xyz, build_projection_depth_buffer(xyz, cam, 64, 64))
    assert leaky[is_back].mean() > 0.3, "precondition: the center-only buffer must leak"
    radius = torch.full((xyz.shape[0],), spacing)  # footprint ~ point spacing
    vis = visible(cam, xyz, build_splat_depth_buffer(xyz, radius, cam, 64, 64))
    assert vis[is_back].mean() < 0.02, vis[is_back].mean()
    in_view = project_points_to_camera(xyz, cam)[2].numpy()
    assert vis[~is_back & in_view].mean() > 0.95, "the occluding surface itself must stay visible"


def test_transparent_gaussians_do_not_occlude():
    cam, xyz, is_back, spacing = scene()
    radius = torch.tensor(np.where(is_back, spacing, 0.0), dtype=torch.float32)  # front wall: radius 0
    vis = visible(cam, xyz, build_splat_depth_buffer(xyz, radius, cam, 64, 64))
    in_view = project_points_to_camera(xyz, cam)[2].numpy()
    assert vis[is_back & in_view].mean() > 0.95


def test_occluder_radii():
    scales = np.log(np.array([[0.1, 0.2, 0.4], [0.1, 0.2, 0.4]]))
    r = occluder_radii(scales, np.array([0.9, 0.1]), sigma=1.5, min_opacity=0.3)
    assert np.isclose(r[0], 0.3) and r[1] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
