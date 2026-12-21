#!/usr/bin/env python3
"""Re-run MCM on saved feature-field results without re-running SAM.

Every <view>.npz written by run_feature_field_segmentation.py keeps the SAM masks (initial_masks), the edge
map and the depth map, so MCM can be repeated with other settings, e.g. with the filling of pixels that no
SAM mask covers (MCM_FILL_UNASSIGNED=1, segmentation/mask_fill.py):

  MCM_FILL_UNASSIGNED=1 python script/refill_masks.py --feature_field_dir output/lerf/ramen/feature_field \
      --image_dir data/lerf/ramen/images --dino_cache_dir cache/dino_features/lerf/ramen \
      --out_dir output/lerf/ramen/feature_field_fill

MCM_* environment variables override the config as in run_feature_field_segmentation.py.
--shard i/n processes every n-th view starting at i (run several in parallel).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "script"))

from run_feature_field_segmentation import apply_env_overrides, save_result  # noqa: E402
from segmentation import FeatureFieldConfig, FeatureFieldPipeline  # noqa: E402
from segmentation.feature_field_pipeline import MaskRegion, _compute_bbox  # noqa: E402


def gpu_build_regions(masks, feature_map, depth_map=None):
    """Same regions as RegionFeatureLifter.build_regions (mean feature / depth per mask), pooled on the GPU
    with one matrix product per mask instead of an (H, W, D) CPU copy."""
    if not len(masks):
        return []
    h, w = masks[0].shape
    if depth_map is not None and depth_map.shape != (h, w):
        depth_map = np.asarray(Image.fromarray(np.asarray(depth_map, np.float32)).resize((w, h), Image.BILINEAR),
                               np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    up = F.interpolate(feature_map.to(dev).float().permute(2, 0, 1).unsqueeze(0), size=(h, w), mode="bilinear",
                       align_corners=False).squeeze(0).reshape(feature_map.shape[-1], -1)
    regions = []
    for idx, mask in enumerate(masks):
        area = int(mask.sum())
        if area == 0:
            continue
        pooled = (up @ torch.from_numpy(mask.reshape(-1).astype(np.float32)).to(dev) / (area + 1e-6)).cpu()
        regions.append(MaskRegion(mask=mask, feature=pooled, area=area, bbox=_compute_bbox(mask), region_id=idx,
                                  source_ids=[idx], mean_depth=float(depth_map[mask].mean()) if depth_map is not None
                                  else 0.0))
    return regions


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feature_field_dir", type=Path, required=True)
    p.add_argument("--image_dir", type=Path, required=True)
    p.add_argument("--dino_cache_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--sam_checkpoint", default="sam_vit_h_4b8939.pth")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    cfg = FeatureFieldConfig(sam_checkpoint=args.sam_checkpoint, dino_model_name="dinov2_vits14",
                             dino_fallback_models=["dinov2_vits14_reg"], dino_cache_dir=str(args.dino_cache_dir),
                             depth_cache_dir=None, depth_gradient_sigma=1.5)
    apply_env_overrides(cfg)
    cfg.depth_cache_dir = None
    pipe = FeatureFieldPipeline(cfg, sam_generator=object())   # no automatic mask generation
    pipe.depth_estimator = None
    pipe.feature_lifter.build_regions = gpu_build_regions
    predictor = None
    if cfg.fill_unassigned and cfg.fill_sam_prompts:            # SAM point prompts split large uncovered regions
        from segment_anything import SamPredictor, sam_model_registry
        sam = sam_model_registry["vit_h"](checkpoint=args.sam_checkpoint).to("cuda" if torch.cuda.is_available() else "cpu")
        predictor = SamPredictor(sam.eval())

    i, n = map(int, args.shard.split("/"))
    files = sorted(args.feature_field_dir.glob("*.npz"))[i::n]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    images = {q.stem: q for q in args.image_dir.iterdir()}
    for k, path in enumerate(files):
        out = args.out_dir / path.name
        if args.skip_existing and out.exists():
            continue
        t0 = time.time()
        z = np.load(path, allow_pickle=True)
        name = str(z["image_name"])
        init = np.asarray(z["initial_masks"], bool)
        edge_map = z["edge_map"]
        depth_map = z["depth_map"] if "depth_map" in z.files else None
        image = np.array(Image.open(images[name]).convert("RGB"))
        with torch.no_grad():
            feature_map = pipe._get_feature_map(image, name)
        depth_grad = pipe._compute_depth_gradients(depth_map) if (depth_map is not None and cfg.use_depth) else None
        with torch.no_grad():
            regions = pipe.refine_masks(list(init), edge_map, feature_map, depth_map, depth_grad,
                                        image=image, sam_predictor=predictor)
        save_result(out, name, {"regions": regions, "edge_map": edge_map, "depth_map": depth_map,
                                "initial_masks": init})
        print(f"[{k + 1}/{len(files)}] {name}: {len(init)} SAM masks -> {len(regions)} regions "
              f"({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
