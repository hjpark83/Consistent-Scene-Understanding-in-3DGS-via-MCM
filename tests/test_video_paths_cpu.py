"""CPU tests for the camera paths in script/make_consistency_video.py.  Run: python tests/test_video_paths_cpu.py"""
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "script"))

from make_consistency_video import (camera_pose, focus_point, interp_path, look_at, make_camera,  # noqa: E402
                                    orbit_path, step_degrees)
from utils.object_utils import CpuCamera  # noqa: E402
from utils.feature_lifting import project_points_to_camera  # noqa: E402


def ring_cameras(n=24, radius=3.0, height=1.0, target=np.array([0.5, -0.2, 0.3])):
    up = np.array([0.0, 0.0, 1.0])
    cams = []
    for i, a in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False)):
        c = target + np.array([radius * np.cos(a), radius * np.sin(a), height])
        R = look_at(c, target, up)
        cams.append(CpuCamera(R, -R.T @ c, 1.0, 0.8, 640, 480, f"frame_{i:05d}"))
    return cams, target, up


def project(cam, p):
    ndc, depth, valid = project_points_to_camera(torch.tensor(p[None], dtype=torch.float32), cam)
    return ndc[0].numpy(), float(depth[0]), bool(valid[0])


def test_look_at_projects_target_to_center():
    cams, target, _ = ring_cameras()
    for cam in cams[:5]:
        ndc, depth, valid = project(cam, target)
        assert valid and depth > 0 and np.abs(ndc).max() < 1e-4, ndc
        R, c = camera_pose(cam)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert np.linalg.det(R) > 0


def test_look_at_keeps_up_vector_up():
    cams, target, up = ring_cameras()
    above = target + 0.5 * up
    ndc, _, _ = project(cams[0], above)
    assert ndc[1] < 0, "a point above the target must appear in the upper half (NDC y < 0, image y down)"


def test_orbit_recovers_ring():
    cams, target, up = ring_cameras()
    poses = orbit_path(cams, 36, 1.0, 0.0)
    centers = np.stack([c for _, c in poses])
    assert np.allclose(np.linalg.norm((centers - target)[:, :2], axis=1), 3.0, atol=1e-3)
    assert np.allclose(centers[:, 2] - target[2], 1.0, atol=1e-3)
    for R, c in poses[::6]:
        cam = make_camera(R, c, cams[0], 320, "x")
        ndc, depth, valid = project(cam, target)
        assert valid and np.abs(ndc).max() < 1e-4


def test_interp_passes_through_keyframes():
    cams, _, _ = ring_cameras(n=10)
    poses = interp_path(cams, frames=91, keyframes=10, loop=False)  # 10 keys, t in [0, 9] -> every 10th frame is a key
    for k in range(10):
        R, c = poses[k * 10]
        R0, c0 = camera_pose(cams[k])
        assert np.allclose(c, c0, atol=1e-6) and np.allclose(R, R0, atol=1e-6)
    looped = interp_path(cams, frames=50, keyframes=10, loop=True)
    assert np.allclose(looped[0][1], looped[-1][1], atol=1e-6), "looped path must end where it starts"


def test_make_camera_keeps_aspect_even():
    cams, _, _ = ring_cameras()
    R, c = camera_pose(cams[0])
    cam = make_camera(R, c, cams[0], 481, "x")
    assert cam.image_width == 481 and cam.image_height % 2 == 0
    assert abs(cam.image_height - 481 * 480 / 640) <= 1


def test_deg_per_frame_gives_constant_speed():
    cams, target, _ = ring_cameras(n=24)
    half = cams[:13]                                   # 180 degrees of the ring, unevenly sampled below
    uneven = [half[i] for i in (0, 1, 2, 3, 4, 8, 12)]
    poses = interp_path(uneven, frames=0, keyframes=7, loop=False, deg_per_frame=0.5)
    steps = step_degrees(poses, focus_point(uneven))
    assert abs(len(poses) - 180 / 0.5) < 0.05 * 360, len(poses)
    assert np.allclose(steps, steps.mean(), rtol=0.05), (steps.min(), steps.max())
    assert abs(steps.mean() - 0.5) < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
