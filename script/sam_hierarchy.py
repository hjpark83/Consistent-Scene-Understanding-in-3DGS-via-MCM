#!/usr/bin/env python3
"""
Multi-granularity SAM masks (overlapping: whole / part / subpart are all kept) for every
view of a scene, so that objects split into parts in every flat MCM partition (keyboard
keys, figure pieces) still have whole-object evidence (ViT-H: a few seconds / view on GPU, ~1.5 min on CPU).

Output: <out_dir>/<view>.npz  masks = packbits(bool (K, H, W), axis=-1), width, height,
        area, predicted_iou, stability_score. Existing files are skipped (resumable).

  python script/sam_hierarchy.py -s data/office_desk --views_from output/office_desk/depth_aware/consensus/view_labels.json \
      --out_dir output/office_desk/sam_hierarchy
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source", required=True)
    p.add_argument("--views_from", required=True, help="view_labels.json (its 'views' list) or a directory of <view>.npz")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--checkpoint", default=str(Path.home() / ".cache/sam/sam_vit_h_4b8939.pth"))
    p.add_argument("--model_type", default="vit_h")
    p.add_argument("--width", type=int, default=1024, help="Images are resized to this width (SAM works at 1024)")
    p.add_argument("--points_per_side", type=int, default=32)
    p.add_argument("--pred_iou_thresh", type=float, default=0.86)
    p.add_argument("--stability_score_thresh", type=float, default=0.92)
    p.add_argument("--box_nms_thresh", type=float, default=0.95,
                   help="Box NMS between masks. SAM's default 0.7 deletes a whole object whenever one of its parts "
                        "has a similar box and a higher score (a bottle body without its cap); the hierarchy needs "
                        "both, so only near-duplicate boxes are suppressed")
    p.add_argument("--min_mask_region_area", type=int, default=100)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reverse", action="store_true", help="Process views last-to-first (run two workers on one scene)")
    args = p.parse_args()

    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    torch.set_num_threads(args.threads)
    src = Path(args.views_from)
    views = json.loads(src.read_text())["views"] if src.suffix == ".json" else sorted(f.stem for f in src.glob("*.npz"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = {f.stem: f for f in (Path(args.source) / "images").iterdir()}
    todo = [v for v in (views[::-1] if args.reverse else views) if not (out / f"{v}.npz").exists()]
    print(f"{len(views)} views, {len(todo)} to do", flush=True)
    if not todo:
        return
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint).to(args.device).eval()
    gen = SamAutomaticMaskGenerator(sam, points_per_side=args.points_per_side, pred_iou_thresh=args.pred_iou_thresh,
                                    stability_score_thresh=args.stability_score_thresh,
                                    box_nms_thresh=args.box_nms_thresh, min_mask_region_area=args.min_mask_region_area)
    for i, v in enumerate(todo):
        if (out / f"{v}.npz").exists():  # done by another worker meanwhile
            continue
        t = time.time()
        img = Image.open(images[v]).convert("RGB")
        h = int(round(img.height * args.width / img.width))
        a = np.asarray(img.resize((args.width, h), Image.BILINEAR))
        with torch.no_grad():
            ms = gen.generate(a)
        seg = np.stack([m["segmentation"] for m in ms]) if ms else np.zeros((0, h, args.width), bool)
        tmp = out / f"{v}.tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, masks=np.packbits(seg, axis=-1), width=args.width, height=h,
                            area=np.array([m["area"] for m in ms], np.int64),
                            predicted_iou=np.array([m["predicted_iou"] for m in ms], np.float32),
                            stability_score=np.array([m["stability_score"] for m in ms], np.float32))
        tmp.rename(out / f"{v}.npz")
        print(f"[{i + 1}/{len(todo)}] {v}: {len(ms)} masks, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
