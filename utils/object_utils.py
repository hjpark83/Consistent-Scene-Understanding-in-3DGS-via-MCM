"""Shared helpers for the 3D object-ID scripts: COLMAP cameras without a GPU, ID statistics,
object colours / prototypes, a nearest-depth ID splat and an ffmpeg video writer."""
import colorsys
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from scene.colmap_loader import (qvec2rotmat, read_extrinsics_binary, read_extrinsics_text,
                                 read_intrinsics_binary, read_intrinsics_text)
from utils.feature_lifting import ndc_to_pixel_indices, project_points_to_camera
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2

SH_C0 = 0.28209479177387814
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ----------------------------------------------------------------------------- cameras
class CpuCamera:
    """Minimal camera with the attributes the projection / rasterization code reads."""

    def __init__(self, R, T, fovx, fovy, width, height, name):
        self.R, self.T, self.FoVx, self.FoVy = R, T, fovx, fovy
        self.image_width, self.image_height, self.image_name = width, height, name
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1)
        proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1)
        self.full_proj_transform = self.world_view_transform @ proj
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def load_cameras(source):
    """All COLMAP cameras of <source>/sparse/0, sorted by image name."""
    sparse = Path(source) / "sparse/0"
    try:
        extr = read_extrinsics_binary(str(sparse / "images.bin"))
        intr = read_intrinsics_binary(str(sparse / "cameras.bin"))
    except Exception:
        extr = read_extrinsics_text(str(sparse / "images.txt"))
        intr = read_intrinsics_text(str(sparse / "cameras.txt"))
    cams = []
    for e in extr.values():
        c = intr[e.camera_id]
        fx = c.params[0]
        fy = c.params[1] if c.model in ("PINHOLE", "OPENCV", "FULL_OPENCV") else c.params[0]
        R = np.transpose(qvec2rotmat(e.qvec))
        cams.append(CpuCamera(R, np.asarray(e.tvec), focal2fov(fx, c.width), focal2fov(fy, c.height),
                              c.width, c.height, Path(e.name).stem))
    return sorted(cams, key=lambda cam: cam.image_name)


def id_stats(mask_ids, opacity):
    assigned = mask_ids >= 0
    out = {"assigned": float(assigned.mean()),
           "assigned_opacity_weighted": float(opacity[assigned].sum() / max(opacity.sum(), 1e-9)),
           "unique_ids": int(len(np.unique(mask_ids[assigned])))}
    if assigned.any():
        counts = np.sort(np.unique(mask_ids[assigned], return_counts=True)[1])[::-1]
        cum = np.cumsum(counts) / counts.sum()
        out["ids_for_90pct"] = int(np.searchsorted(cum, 0.9) + 1)
        out["ids_for_99pct"] = int(np.searchsorted(cum, 0.99) + 1)
        out["ids_with_lt_100_gaussians"] = int((counts < 100).sum())
    return out


# ----------------------------------------------------------------------------- colours / prototypes
def robust_minmax(x, low=1.0, high=99.0):
    lo = np.percentile(x, low, axis=0)
    hi = np.percentile(x, high, axis=0)
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)


def rgb_to_sh(rgb):
    return (rgb - 0.5) / SH_C0


def distinct_colors(n):
    out = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        s = 0.65 + 0.3 * ((i // 7) % 2)
        l = 0.45 + 0.15 * ((i // 3) % 2)
        out[i] = colorsys.hls_to_rgb(h, l, s)
    return out


def object_prototypes(views, view_names, mapping, num_ids):
    """Area-weighted mean of the L2-normalised DINO features of all 2D masks mapped to each object."""
    dim = next(v.features.shape[1] for v in views.values() if v.feature_dim > 0)
    sums = np.zeros((num_ids, dim), dtype=np.float64)
    weights = np.zeros(num_ids, dtype=np.float64)
    for (v, local), gid in mapping.items():
        if gid < 0 or gid >= num_ids:
            continue
        view = views[view_names[v]]
        feat = view.features[local].numpy().astype(np.float64)
        feat /= max(np.linalg.norm(feat), 1e-8)
        area = float(view.areas[local])
        sums[gid] += area * feat
        weights[gid] += area
    protos = sums / np.maximum(weights[:, None], 1e-9)
    norms = np.linalg.norm(protos, axis=1, keepdims=True)
    protos = np.where(norms > 1e-8, protos / np.maximum(norms, 1e-8), 0.0)
    return protos.astype(np.float32), weights > 0


def pca_colors(prototypes, valid):
    rgb = np.full((prototypes.shape[0], 3), 0.5, dtype=np.float32)
    if valid.sum() < 3:
        return rgb
    x = prototypes[valid]
    mean = x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    rgb[valid] = robust_minmax((x - mean) @ vt[:3].T, low=2.0, high=98.0)
    return rgb


# ----------------------------------------------------------------------------- 2D views of the 3D IDs
def splat_id_map(xyz_t, ids, camera, height, width, scale=0.5, max_fill_px=6):
    """Nearest-depth splat of Gaussian centers at `scale` resolution, small holes filled from the
    nearest splat, upsampled to (height, width). Background stays -1."""
    from scipy import ndimage

    h, w = max(1, int(round(height * scale))), max(1, int(round(width * scale)))
    ndc, depth, valid = project_points_to_camera(xyz_t, camera)
    xi, yi = ndc_to_pixel_indices(ndc, w, h)
    valid = valid.numpy() & (ids >= 0)
    flat = (yi.numpy() * w + xi.numpy())[valid]
    d = depth.numpy()[valid]
    gid = ids[valid]
    order = np.lexsort((d, flat))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = flat[order][1:] != flat[order][:-1]
    small = np.full(h * w, -1, dtype=np.int64)
    small[flat[order][first]] = gid[order][first]
    small = small.reshape(h, w)
    empty = small < 0
    if empty.any() and (~empty).any():
        dist, (iy, ix) = ndimage.distance_transform_edt(empty, return_indices=True)
        small = np.where(empty & (dist <= max_fill_px), small[iy, ix], small)
    yy = (np.arange(height) * h // height).clip(0, h - 1)
    xx = (np.arange(width) * w // width).clip(0, w - 1)
    return small[yy[:, None], xx[None, :]]


# ----------------------------------------------------------------------------- video
def label_panel(img, text, font):
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    box = draw.textbbox((0, 0), text, font=font)
    pad = 6
    draw.rectangle((0, 0, box[2] + 2 * pad, box[3] + 2 * pad), fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil)


def find_ffmpeg():
    """First ffmpeg on PATH / in /usr/bin that has libx264 (conda builds often lack it)."""
    candidates = [shutil.which("ffmpeg"), "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    for exe in dict.fromkeys(c for c in candidates if c and Path(c).exists()):
        encoders = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        if " libx264 " in encoders:
            return exe
    raise SystemExit("no ffmpeg with libx264 found (tried: %s)" % ", ".join(c for c in candidates if c))


class FfmpegWriter:
    def __init__(self, path, width, height, fps, crf):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
