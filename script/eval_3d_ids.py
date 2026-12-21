#!/usr/bin/env python3
"""
Evaluate the *rendered* 3D mask-ID field (not 2D MCM masks) against GT masks.

For every evaluated camera the per-Gaussian IDs are splatted with the feature
rasterizer: IDs are rendered as one-hot channels in chunks of
FEATURE_RASTER_CHANNELS and the pixel label is the arg-max of accumulated
alpha-blending weight (background where total weight < --min_coverage).
This is exactly what a 3DGS viewer would show for the ID field, so the
numbers apply to novel views as well as training views.

Metrics per GT object (LERF-Mask style GT: <gt_mask_dir>/<k>/<object>.png for
camera "test_<k>"):
  * oracle_iou     : best-matching rendered ID chosen independently per view
                     (comparable to the old 2D protocol, but on 3D renders);
  * single_id_iou  : ONE ID per object, chosen to maximize the mean IoU over
                     all views, then scored in every view. The gap to
                     oracle_iou measures cross-view identity inconsistency.

Usage:
  python script/eval_3d_ids.py -m output/lerf/ramen/depth_aware -s data/lerf/ramen \
      --iteration 30000 --gt_mask_dir data/lerf/ramen/test_mask \
      [--mask_ids_npy .../consensus/object_ids.npy] [--save_dir output/lerf/ramen/eval_3d]
"""
import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import FEATURE_RASTER_CHANNELS, render_feature_field  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402


@torch.no_grad()
def render_id_map(camera, gaussians, pipeline, mask_ids, min_coverage=0.5):
    """
    Returns (label_map (H, W) int64 with -1 = background/unassigned, coverage (H, W)).

    Unassigned Gaussians (id -1) get their own channel so they can occlude
    assigned ones instead of being transparent.
    """
    device = gaussians.get_xyz.device
    ids = mask_ids.to(device).long()
    num_ids = int(ids.max().item()) + 1 if (ids >= 0).any() else 0
    labels = torch.where(ids >= 0, ids, torch.full_like(ids, num_ids))  # unassigned -> last label
    num_labels = num_ids + 1
    background = torch.zeros(3, device=device)

    best_weight = None
    best_label = None
    coverage = None
    for start in range(0, num_labels, FEATURE_RASTER_CHANNELS):
        local = labels - start
        in_chunk = (local >= 0) & (local < FEATURE_RASTER_CHANNELS)
        onehot = torch.zeros(ids.shape[0], FEATURE_RASTER_CHANNELS, device=device)
        onehot[in_chunk, local[in_chunk]] = 1.0
        feature_map = render_feature_field(camera, gaussians, pipeline, background, feature_tensor=onehot)["feature_map"]
        chunk_weight, chunk_arg = feature_map.max(dim=0)
        chunk_sum = feature_map.sum(dim=0)
        if best_weight is None:
            best_weight, best_label, coverage = chunk_weight, chunk_arg + start, chunk_sum
        else:
            better = chunk_weight > best_weight
            best_weight = torch.where(better, chunk_weight, best_weight)
            best_label = torch.where(better, chunk_arg + start, best_label)
            coverage = coverage + chunk_sum

    label_map = best_label.clone()
    label_map[(coverage < min_coverage) | (best_label >= num_ids)] = -1
    return label_map.cpu().numpy().astype(np.int64), coverage.cpu().numpy()


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def evaluate(label_maps, gt_masks_per_view):
    """label_maps: {view: (H, W)}, gt_masks_per_view: {view: {obj: bool (H, W)}}."""
    objects = sorted({obj for masks in gt_masks_per_view.values() for obj in masks})
    per_object = {}
    for obj in objects:
        views = [v for v in gt_masks_per_view if obj in gt_masks_per_view[v]]
        # IoU of every candidate ID in every view where the object is annotated.
        candidate_ids = set()
        for v in views:
            gt = gt_masks_per_view[v][obj]
            candidate_ids.update(int(x) for x in np.unique(label_maps[v][gt]) if x >= 0)
        if not candidate_ids:
            per_object[obj] = {"views": len(views), "oracle_iou": 0.0, "single_id_iou": 0.0, "single_id": -1}
            continue
        table = np.array([[iou(gt_masks_per_view[v][obj], label_maps[v] == cid) for v in views]
                          for cid in sorted(candidate_ids)])  # (ids, views)
        ids_sorted = sorted(candidate_ids)
        best_single = int(np.argmax(table.mean(axis=1)))
        per_object[obj] = {
            "views": len(views),
            "oracle_iou": float(table.max(axis=0).mean()),
            "single_id_iou": float(table[best_single].mean()),
            "single_id": int(ids_sorted[best_single]),
            "oracle_ids": [int(ids_sorted[i]) for i in table.argmax(axis=0)],
        }
    summary = {
        "mean_oracle_iou": float(np.mean([o["oracle_iou"] for o in per_object.values()])) if per_object else 0.0,
        "mean_single_id_iou": float(np.mean([o["single_id_iou"] for o in per_object.values()])) if per_object else 0.0,
        "objects": len(per_object),
    }
    summary["consistency_gap"] = summary["mean_oracle_iou"] - summary["mean_single_id_iou"]
    return summary, per_object


def load_gt(gt_mask_dir, shape_by_view):
    gt = {}
    for view_dir in sorted(Path(gt_mask_dir).iterdir()):
        if not view_dir.is_dir():
            continue
        view = f"test_{view_dir.name}"
        if view not in shape_by_view:
            print(f"  [warn] no camera named {view}; skipping GT {view_dir}")
            continue
        h, w = shape_by_view[view]
        gt[view] = {}
        for png in sorted(view_dir.glob("*.png")):
            mask = Image.open(png).convert("L")
            if mask.size != (w, h):
                mask = mask.resize((w, h), Image.NEAREST)
            gt[view][png.stem] = np.asarray(mask) > 0
    return gt


def colorize(label_map):
    rng = np.random.default_rng(0)
    palette = rng.integers(40, 255, size=(int(label_map.max()) + 2, 3), dtype=np.uint8)
    out = np.zeros((*label_map.shape, 3), dtype=np.uint8)
    valid = label_map >= 0
    out[valid] = palette[label_map[valid]]
    return out


def main():
    parser = ArgumentParser(description="Evaluate rendered 3D mask IDs")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--gt_mask_dir", default="", help="LERF-Mask style GT dir (<k>/<object>.png per test_<k>)")
    parser.add_argument("--mask_ids_npy", default="", help="Evaluate these per-Gaussian IDs instead of the PLY's")
    parser.add_argument("--views", nargs="*", default=None, help="Camera names to render (default: GT views)")
    parser.add_argument("--min_coverage", type=float, default=0.5)
    parser.add_argument("--save_dir", default="")
    parser.add_argument("--output_json", default="")
    args = get_combined_args(parser)

    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(model.extract(args), gaussians, load_iteration=args.iteration, shuffle=False)
    cameras = {cam.image_name: cam for cam in scene.getTrainCameras() + scene.getTestCameras()}

    if args.mask_ids_npy:
        mask_ids = torch.from_numpy(np.load(args.mask_ids_npy)).long()
    else:
        mask_ids = gaussians.mask_ids.long()
    if mask_ids.numel() != gaussians.get_xyz.shape[0]:
        raise ValueError(f"mask_ids ({mask_ids.numel()}) do not match Gaussians ({gaussians.get_xyz.shape[0]})")

    gt = {}
    if args.gt_mask_dir:
        gt = load_gt(args.gt_mask_dir, {n: (c.image_height, c.image_width) for n, c in cameras.items()})
    view_names = args.views if args.views else sorted(gt)
    if not view_names:
        raise ValueError("Nothing to render: pass --gt_mask_dir or --views")

    pipe = pipeline.extract(args)
    label_maps = {}
    for name in view_names:
        label_maps[name], _ = render_id_map(cameras[name], gaussians, pipe, mask_ids, args.min_coverage)
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            Image.fromarray(colorize(label_maps[name])).save(os.path.join(args.save_dir, f"{name}_ids.png"))
            np.save(os.path.join(args.save_dir, f"{name}_ids.npy"), label_maps[name])

    report = {"model": args.model_path, "iteration": scene.loaded_iter,
              "train_cameras": len(scene.getTrainCameras()), "test_cameras": len(scene.getTestCameras()),
              "held_out_views": [n for n in view_names if n not in {c.image_name for c in scene.getTrainCameras()}],
              "unique_ids": int(len(torch.unique(mask_ids[mask_ids >= 0])))}
    if gt:
        summary, per_object = evaluate(label_maps, gt)
        report.update(summary=summary, per_object=per_object)
        print(json.dumps(summary, indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(report, open(args.output_json, "w"), indent=2)


if __name__ == "__main__":
    main()
