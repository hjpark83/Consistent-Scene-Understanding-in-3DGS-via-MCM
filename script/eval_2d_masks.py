"""Evaluate 2D MCM masks (feature_field/<view>.npz) against GT object masks: mIoU and boundary IoU.

  python script/eval_2d_masks.py --feature-field-dir output/lerf/ramen/feature_field --gt-mask-dir data/lerf/ramen/test_mask
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData


def mask_to_boundary(mask, dilation_ratio=0.02):
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = int(round(dilation_ratio * img_diag))
    dilation = max(dilation, 1)
    new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
    mask_erode = new_mask_erode[1 : h + 1, 1 : w + 1]
    return mask - mask_erode


def boundary_iou(gt, dt, dilation_ratio=0.02):
    gt = (gt > 0).astype(np.uint8)
    dt = (dt > 0).astype(np.uint8)
    gt_boundary = mask_to_boundary(gt, dilation_ratio)
    dt_boundary = mask_to_boundary(dt, dilation_ratio)
    union = ((gt_boundary + dt_boundary) > 0).sum()
    if union == 0:
        return 1.0
    intersection = ((gt_boundary * dt_boundary) > 0).sum()
    return float(intersection / union)


def mask_iou(gt, pred):
    gt = gt > 0
    pred = pred > 0
    union = np.logical_or(gt, pred).sum()
    if union == 0:
        return 1.0
    intersection = np.logical_and(gt, pred).sum()
    return float(intersection / union)


def resize_mask(mask, target_shape):
    return np.array(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (target_shape[1], target_shape[0]), resample=Image.NEAREST
        )
    ) > 0


def load_mask_count_from_ply(ply_path: Path):
    if not ply_path or not ply_path.exists():
        return None
    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"]
    if "mask_id" not in vertex.data.dtype.names:
        return None
    mask_ids = np.asarray(vertex["mask_id"]).astype(np.int64)
    return int(len(np.unique(mask_ids[mask_ids >= 0])))


def evaluate_scene(feature_field_dir: Path, gt_mask_dir: Path):
    iou_scores = {}
    biou_scores = {}
    per_view = {}

    view_dirs = sorted([p for p in gt_mask_dir.iterdir() if p.is_dir()], key=lambda p: int(p.name))
    for view_dir in view_dirs:
        npz_path = feature_field_dir / f"test_{view_dir.name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing prediction file: {npz_path}")

        npz = np.load(npz_path, allow_pickle=True)
        pred_masks = np.asarray(npz["masks"]).astype(bool)
        view_result = {}

        for gt_mask_path in sorted(view_dir.glob("*.png")):
            class_name = gt_mask_path.stem
            gt_mask = np.array(Image.open(gt_mask_path).convert("L")) > 0

            best_iou = -1.0
            best_biou = 0.0
            best_idx = -1
            for idx, pred_mask in enumerate(pred_masks):
                if pred_mask.shape != gt_mask.shape:
                    pred_mask_eval = resize_mask(pred_mask, gt_mask.shape)
                else:
                    pred_mask_eval = pred_mask
                iou = mask_iou(gt_mask, pred_mask_eval)
                if iou > best_iou:
                    best_iou = iou
                    best_biou = boundary_iou(gt_mask.astype(np.uint8), pred_mask_eval.astype(np.uint8))
                    best_idx = idx

            iou_scores.setdefault(class_name, []).append(best_iou)
            biou_scores.setdefault(class_name, []).append(best_biou)
            view_result[class_name] = {
                "best_mask_index": best_idx,
                "iou": best_iou,
                "biou": best_biou,
            }

        per_view[view_dir.name] = view_result

    mean_iou_per_class = {k: float(np.mean(v)) for k, v in sorted(iou_scores.items())}
    mean_biou_per_class = {k: float(np.mean(v)) for k, v in sorted(biou_scores.items())}
    overall_mean_iou = float(np.mean(list(mean_iou_per_class.values()))) if mean_iou_per_class else 0.0
    overall_mean_biou = float(np.mean(list(mean_biou_per_class.values()))) if mean_biou_per_class else 0.0

    return {
        "mean_iou_per_class": mean_iou_per_class,
        "mean_biou_per_class": mean_biou_per_class,
        "overall_mean_iou": overall_mean_iou,
        "overall_mean_biou": overall_mean_biou,
        "per_view": per_view,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate LERF feature-field masks against GT test masks.")
    parser.add_argument("--feature-field-dir", type=Path, required=True)
    parser.add_argument("--gt-mask-dir", type=Path, required=True)
    parser.add_argument("--ply-path", type=Path, default=None, help="Optional point cloud PLY for counting unique 3D mask IDs.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    results = evaluate_scene(args.feature_field_dir, args.gt_mask_dir)
    mask_count = load_mask_count_from_ply(args.ply_path) if args.ply_path else None
    if mask_count is not None:
        results["num_masks_3d"] = mask_count

    print(json.dumps(results, indent=2))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
