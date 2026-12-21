#!/usr/bin/env python3
"""
View-consistency video: a smooth novel-view camera path with side-by-side panels
RGB | object feature | object ID, each a 3DGS rasterization of per-Gaussian colours,
so an object keeps its colour over the whole path iff its Gaussians share one ID.

Camera paths
  interp : spline through evenly spaced training cameras
  orbit  : full circle around the point all cameras look at (360-degree captures: Mip-NeRF 360, T&T)
  arc    : back-and-forth sweep over the captured azimuth range (hand-held object-centric captures: LERF)

  python script/make_consistency_video.py -s data/lerf/ramen -m output/lerf/ramen/depth_aware \
      --feature_field_dir output/lerf/ramen/feature_field \
      --ids output/lerf/ramen/depth_aware/consensus/mask_ids.npy \
      --labels output/lerf/ramen/depth_aware/consensus/view_labels.npy \
      --path arc --frames 240 --out ramen.mp4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFont
from plyfile import PlyData
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation, RotationSpline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.consensus_grouping import fill_unassigned_by_knn, masks_to_global  # noqa: E402
from utils.object_utils import (FONT_PATH, CpuCamera, FfmpegWriter, distinct_colors, label_panel,  # noqa: E402
                                load_cameras, object_prototypes, pca_colors)


# ----------------------------------------------------------------------------- cameras
def camera_pose(cam):
    """(C2W rotation, camera center) of a 3DGS-convention camera (R stored C2W, T = W2C translation)."""
    R = np.asarray(cam.R, dtype=np.float64)
    return R, -R @ np.asarray(cam.T, dtype=np.float64)


def make_camera(R_c2w, center, ref, width, name):
    height = int(round(width * ref.image_height / ref.image_width / 2)) * 2
    T = -R_c2w.T @ center
    return CpuCamera(R_c2w.astype(np.float64), T, ref.FoVx, ref.FoVy, width, height, name)


def focus_point(cams):
    """Point closest (least squares) to all optical axes: what the capture looks at."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for R, c in map(camera_pose, cams):
        P = np.eye(3) - np.outer(R[:, 2], R[:, 2])
        A += P
        b += P @ c
    return np.linalg.solve(A, b)


def step_degrees(poses, target):
    """Camera motion per step in degrees: the larger of the view rotation and the angle the camera's
    move subtends at the scene (an orbit of 1 degree around the target is 1 degree either way)."""
    R = Rotation.from_matrix(np.stack([p[0] for p in poses]))
    C = np.stack([p[1] for p in poses])
    rot = np.degrees((R[1:] * R[:-1].inv()).magnitude())
    dist = np.linalg.norm(C - target, axis=1)
    move = np.degrees(np.arctan2(np.linalg.norm(np.diff(C, axis=0), axis=1), np.minimum(dist[1:], dist[:-1])))
    return np.maximum(rot, move)


def interp_path(cams, frames, keyframes, loop, deg_per_frame=0.0):
    """Spline through evenly spaced cameras. With deg_per_frame the spline is re-timed to constant camera
    speed and `frames` becomes (path length / deg_per_frame)."""
    idx = np.linspace(0, len(cams) - 1, keyframes).round().astype(int)
    poses = [camera_pose(cams[i]) for i in idx]
    if loop:  # go back along the same keys so the video loops seamlessly
        poses = poses + poses[-2::-1]
    t = np.arange(len(poses), dtype=np.float64)
    centers = np.stack([p[1] for p in poses])
    rots = Rotation.from_matrix(np.stack([p[0] for p in poses]))
    pos_spline = make_interp_spline(t, centers, k=min(3, len(t) - 1))
    rot_spline = RotationSpline(t, rots)
    ts = np.linspace(0, t[-1], frames)
    if deg_per_frame > 0:
        dense = np.linspace(0, t[-1], 100 * len(t) + 1)
        travel = np.r_[0, np.cumsum(step_degrees([(rot_spline(x).as_matrix(), pos_spline(x)) for x in dense],
                                                 focus_point(cams)))]
        frames = max(2, int(round(travel[-1] / deg_per_frame)))
        ts = np.interp(np.linspace(0, travel[-1], frames, endpoint=not loop), travel, dense)
    return [(rot_spline(x).as_matrix(), pos_spline(x)) for x in ts]


def look_at(center, target, up):
    z = target - center
    z /= np.linalg.norm(z)
    y = -up - np.dot(-up, z) * z  # COLMAP camera: x right, y down, z forward
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def orbit_path(cams, frames, radius_scale, height_offset):
    poses = [camera_pose(c) for c in cams]
    centers = np.stack([p[1] for p in poses])
    dirs = np.stack([p[0][:, 2] for p in poses])
    up = -np.mean([p[0][:, 1] for p in poses], axis=0)
    up /= np.linalg.norm(up)
    # Point closest (least squares) to all optical axes = what the capture orbits around.
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(centers, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    target = np.linalg.solve(A, b)
    rel = centers - target
    heights = rel @ up
    planar = rel - np.outer(heights, up)
    radius = np.median(np.linalg.norm(planar, axis=1)) * radius_scale
    height = np.median(heights) + height_offset * radius
    e1 = planar[0] / np.linalg.norm(planar[0])
    e2 = np.cross(up, e1)
    out = []
    for a in np.linspace(0, 2 * np.pi, frames, endpoint=False):
        pos = target + up * height + radius * (np.cos(a) * e1 + np.sin(a) * e2)
        out.append((look_at(pos, target, up), pos))
    return out



def arc_path(cams, frames, radius_scale, height_offset, margin=0.1):
    """Smooth sweep over the azimuth range the capture actually covers (around the point all optical axes
    meet), back and forth so the video loops. Handheld captures such as LERF are not taken in one continuous
    sweep, so splining through cameras in name order jumps around; a full orbit would leave the captured
    side of the scene. 360-degree captures get (almost) the full circle."""
    poses = [camera_pose(c) for c in cams]
    centers = np.stack([p[1] for p in poses])
    dirs = np.stack([p[0][:, 2] for p in poses])
    up = -np.mean([p[0][:, 1] for p in poses], axis=0)
    up /= np.linalg.norm(up)
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(centers, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    target = np.linalg.solve(A, b)
    rel = centers - target
    heights = rel @ up
    planar = rel - np.outer(heights, up)
    radius = np.median(np.linalg.norm(planar, axis=1)) * radius_scale
    height = np.median(heights) + height_offset * radius
    e1 = planar[0] / np.linalg.norm(planar[0])
    e2 = np.cross(up, e1)
    az = np.sort(np.arctan2(planar @ e2, planar @ e1) % (2 * np.pi))
    gaps = np.diff(np.r_[az, az[0] + 2 * np.pi])
    g = int(np.argmax(gaps))
    start, span = az[(g + 1) % len(az)], 2 * np.pi - gaps[g]
    start, span = start + margin * span, (1 - 2 * margin) * span
    out = []
    for t in np.linspace(0, 1, frames, endpoint=False):
        a = start + span * (0.5 - 0.5 * np.cos(2 * np.pi * t))   # ease out and back
        pos = target + up * height + radius * (np.cos(a) * e1 + np.sin(a) * e2)
        out.append((look_at(pos, target, up), pos))
    return out

# ----------------------------------------------------------------------------- renderers
class Renderer:
    """3DGS rasterization with per-Gaussian RGB override colours (what a 3DGS viewer shows)."""

    def __init__(self, ply_path, sh_degree):
        from scene.gaussian_model import GaussianModel

        self.gaussians = GaussianModel(sh_degree)
        self.gaussians.load_ply(str(ply_path))
        self.gaussians.active_sh_degree = self.gaussians.max_sh_degree
        self.bg = torch.zeros(3, device="cuda")

    @torch.no_grad()
    def _raster(self, cam, colors_precomp):
        import math

        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        pc = self.gaussians
        settings = GaussianRasterizationSettings(
            image_height=int(cam.image_height), image_width=int(cam.image_width),
            tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5), bg=self.bg,
            scale_modifier=1.0, viewmatrix=cam.world_view_transform.float().cuda(),
            projmatrix=cam.full_proj_transform.float().cuda(), sh_degree=pc.active_sh_degree,
            campos=cam.camera_center.float().cuda(), prefiltered=False, debug=False)
        means2d = torch.zeros_like(pc.get_xyz)
        image, _, _ = GaussianRasterizer(raster_settings=settings)(
            means3D=pc.get_xyz, means2D=means2d,
            shs=pc.get_features if colors_precomp is None else None, sh_objs=pc.get_objects,
            colors_precomp=colors_precomp, opacities=pc.get_opacity,
            scales=pc.get_scaling, rotations=pc.get_rotation, cov3D_precomp=None)
        return image.clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    def render(self, cam, color_sets):
        return [self._raster(cam, None if c is None else torch.from_numpy(c).float().cuda()) for c in color_sets]


# ----------------------------------------------------------------------------- panels

class ViewFeatures:
    """The part of a feature-field view that object_prototypes needs (per-mask DINO features and areas)."""

    def __init__(self, features: np.ndarray, areas: np.ndarray):
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        self.areas = torch.from_numpy(np.ascontiguousarray(areas, dtype=np.int32))

    @property
    def feature_dim(self) -> int:
        return 0 if self.features.numel() == 0 else self.features.shape[1]


def load_view_features(directory: Path):
    """Read only `features` / `areas` from each <view>.npz. Decoding the full-resolution masks and edge maps
    (load_feature_field_directory) took ~1 h on Mip-NeRF 360 bicycle (20 GB of npz) on a single core."""
    views = {}
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path, allow_pickle=True) as z:
            name = str(z["image_name"]) if "image_name" in z.files else path.stem
            views[name] = ViewFeatures(z["features"], z["areas"])
    return views


def per_gaussian_palettes(ids, xyz, labels, views, view_names):
    ids = fill_unassigned_by_knn(xyz, ids.astype(np.int64))
    num_ids = int(ids.max()) + 1
    id_pal = distinct_colors(num_ids)
    if labels is not None and views is not None:
        protos, has = object_prototypes(views, view_names, masks_to_global(labels, ids), num_ids)
        feat_pal = pca_colors(protos, has)
    else:
        feat_pal = id_pal
    safe = np.clip(ids, 0, None)
    valid = (ids >= 0)[:, None]
    return ids, (feat_pal[safe] * valid).astype(np.float32), (id_pal[safe] * valid).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source", required=True)
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--ply", default="", help="Gaussian PLY (default: model point_cloud/iteration_<it>)")
    p.add_argument("--feature_field_dir", default="", help="Needed for the object-feature (PCA of DINO prototypes) panel")
    p.add_argument("--ids", required=True, help="Per-Gaussian IDs (.npy) or 'PLY' for the PLY's mask_id")
    p.add_argument("--labels", default="", help="view_labels.npy from assign_consensus_ids.py (feature panel)")
    p.add_argument("--path", choices=["interp", "orbit", "arc"], default="interp")
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--keyframes", type=int, default=10)
    p.add_argument("--deg_per_frame", type=float, default=0.0,
                   help="Constant camera speed (degrees per frame); sets the frame count from the path length. "
                        "0.6 = a full orbit in 20 s at 30 fps")
    p.add_argument("--no_loop", action="store_true")
    p.add_argument("--orbit_radius_scale", type=float, default=1.0)
    p.add_argument("--orbit_height", type=float, default=0.0, help="Extra height, in units of the orbit radius")
    p.add_argument("--panel_width", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--sh_degree", type=int, default=3)
    p.add_argument("--max_frames", type=int, default=0, help="Debug: stop after N frames")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ply_path = Path(args.ply) if args.ply else Path(args.model_path) / f"point_cloud/iteration_{args.iteration}/point_cloud.ply"
    vertex = PlyData.read(str(ply_path))["vertex"]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], 1).astype(np.float32)
    ids = np.asarray(vertex["mask_id"]) if args.ids == "PLY" else np.load(args.ids)

    views, view_names, labels = None, None, None
    cams = load_cameras(args.source)
    if args.feature_field_dir and args.labels:
        views = load_view_features(Path(args.feature_field_dir))
        cams = [c for c in cams if c.image_name in views]
        view_names = [c.image_name for c in cams]
        labels = np.load(args.labels)
        if labels.shape[1] != len(view_names):
            raise SystemExit(f"labels have {labels.shape[1]} views but {len(view_names)} cameras matched; "
                             "pass the view_labels.npy computed on the same views")

    _, feat_colors, id_colors = per_gaussian_palettes(ids.astype(np.int64), xyz, labels, views, view_names)

    path_cams = [c for c in cams if not c.image_name.startswith("test_")]
    if args.path == "interp":
        poses = interp_path(path_cams, args.frames, args.keyframes, not args.no_loop, args.deg_per_frame)
    else:
        make_path = arc_path if args.path == "arc" else orbit_path
        frames = args.frames
        if args.deg_per_frame > 0:
            dense = make_path(path_cams, 2000, args.orbit_radius_scale, args.orbit_height)
            frames = int(round(step_degrees(dense, focus_point(path_cams)).sum() / args.deg_per_frame))
        poses = make_path(path_cams, frames, args.orbit_radius_scale, args.orbit_height)
    print(f"camera path: {args.path}, {len(poses)} frames, "
          f"{step_degrees(poses, focus_point(path_cams)).mean():.2f} deg/frame")
    if args.max_frames:
        poses = poses[: args.max_frames]

    renderer = Renderer(ply_path, args.sh_degree)
    font = ImageFont.truetype(FONT_PATH, max(14, args.panel_width // 28))
    writer = None
    for f, (R, C) in enumerate(poses):
        cam = make_camera(R, C, path_cams[0], args.panel_width, f"frame_{f:04d}")
        rgb, feat, idimg = renderer.render(cam, [None, feat_colors, id_colors])
        frame = np.concatenate([label_panel(rgb, "RGB", font), label_panel(feat, "Ours: object feature", font),
                                label_panel(idimg, "Ours: object ID", font)], axis=1)
        h, w = frame.shape[:2]
        frame = frame[: h - h % 2, : w - w % 2]
        if writer is None:
            writer = FfmpegWriter(args.out, frame.shape[1], frame.shape[0], args.fps, args.crf)
            Image.fromarray(frame).save(str(Path(args.out).with_suffix(".jpg")), quality=90)  # poster frame
        writer.write(frame)
        if f % 20 == 0:
            print(f"frame {f}/{len(poses)}", flush=True)
    writer.close()
    print(f"saved {args.out} ({len(poses)} frames, {args.fps} fps)")


if __name__ == "__main__":
    main()
