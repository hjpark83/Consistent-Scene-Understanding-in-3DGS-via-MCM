#!/usr/bin/env python3
"""
Write cross-view consistent, object-wise per-view ID maps from 3D consensus IDs.

Every 2D MCM mask takes the majority 3D ID of its Gaussians, so the same object
has the same label in every view and over-segmented pieces of one object merge.
With --fuse (recommended) the maps are additionally refined per view with
utils/view_masks.fuse_view_ids: masks covering several 3D objects are split and
pixels outside every MCM mask are filled from the rendered 3D IDs, both along
SLIC superpixel (image-edge) boundaries.

Outputs (out_dir):
  <view>.png             16-bit labels: 0 background, id + 1 object, 65535 ignore (unknown)
                         -> supervision for a rendered identity field (object_ignore_index=65535)
  vis/<view>.png         colour visualisation (same palette as make_consistency_video.py ID panels)
  object_mask_meta.json  encoding + per-view statistics
  --video FILE           capture-order video: RGB | original per-view masks (per-view colours) | consistent IDs

  python script/write_object_masks.py -s data/lerf/ramen -m output/lerf/ramen/depth_aware \
      --feature_field_dir output/lerf/ramen/feature_field \
      --mask_ids_npy output/lerf/ramen/depth_aware/consensus/mask_ids.npy \
      --labels_npy output/lerf/ramen/depth_aware/consensus/view_labels.npy \
      --fuse --out_dir output/lerf/ramen/object_masks --video output/lerf/ramen/object_masks/views.mp4
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from segmentation import load_feature_field_directory  # noqa: E402
from utils.consensus_grouping import compute_view_labels, masks_to_global  # noqa: E402
from utils.object_utils import FONT_PATH, FfmpegWriter, distinct_colors, label_panel, load_cameras, splat_id_map  # noqa: E402

IGNORE = 65535


def mask_global_ids(mapping, view_idx, num_local):
    return np.array([mapping.get((view_idx, m), -1) for m in range(num_local)], dtype=np.int64)


def raw_mask_ids(local, mask_global):
    """MCM masks relabelled with their majority 3D ID (no refinement). -1 = unknown."""
    lut = np.append(mask_global, -1)
    return lut[np.where(local >= 0, local, len(mask_global))]


def encode(global_map, local):
    """-1 inside an MCM mask = mask with no 3D object -> background 0; -1 outside masks -> ignore."""
    out = np.where(global_map >= 0, global_map + 1, np.where(local >= 0, 0, IGNORE))
    return out.astype(np.uint16)


def colorize(id_map, palette):
    out = np.zeros((*id_map.shape, 3), dtype=np.uint8)
    ok = id_map >= 0
    out[ok] = (palette[id_map[ok] % len(palette)] * 255).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--source", required=True)
    parser.add_argument("-m", "--model_path", default="", help="Needed for --fuse and when --labels_npy is missing")
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--feature_field_dir", required=True)
    parser.add_argument("--mask_ids_npy", required=True)
    parser.add_argument("--labels_npy", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--fuse", action="store_true", help="Split/fill with rendered 3D IDs along superpixels")
    parser.add_argument("--mask_label", default="Original masks",
                        help="Video caption of the per-view input mask panel")
    parser.add_argument("--no_fill", action="store_true", help="With --fuse: keep pixels outside MCM masks unknown")
    parser.add_argument("--complete", action="store_true",
                        help="Leave nothing unassigned: complete the 3D IDs (2D-mask vote, then kNN) and, with --fuse, "
                             "give every remaining unknown pixel the nearest ID snapped to superpixels")
    parser.add_argument("--superpixels", type=int, default=1000)
    parser.add_argument("--split_min_share", type=float, default=0.25)
    parser.add_argument("--min_island", type=float, default=0.0005,
                        help="With --fuse: absorb ID islands smaller than this fraction of the image (0 = off; "
                             ">=0.002 starts eating thin objects such as chopsticks)")
    parser.add_argument("--no_vis", action="store_true")
    parser.add_argument("--video", default="", help="Write a capture-order comparison video (.mp4)")
    parser.add_argument("--video_width", type=int, default=480, help="Panel width of the video")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--views", nargs="*", default=None, help="Only these views (default all)")
    parser.add_argument("--coarse_ids_npy", default="",
                        help="Object-level IDs (script/object_level_ids.py), a coarsening of --mask_ids_npy: also "
                             "writes coarse/<view>.png and adds an object-level panel to the video")
    parser.add_argument("--work_width", type=int, default=0,
                        help="Downsample masks to this width before fusing (0 = native). Much faster for 4K captures; "
                             "the written PNGs then have this resolution too")
    args = parser.parse_args()

    views = load_feature_field_directory(Path(args.feature_field_dir))
    cameras = [c for c in load_cameras(args.source) if c.image_name in views]
    view_names = [c.image_name for c in cameras]
    ids = np.load(args.mask_ids_npy).astype(np.int64)

    xyz = opacity = None
    if args.model_path:
        from plyfile import PlyData

        vertex = PlyData.read(str(Path(args.model_path) / f"point_cloud/iteration_{args.iteration}/point_cloud.ply"))["vertex"]
        xyz = torch.tensor(np.stack([vertex["x"], vertex["y"], vertex["z"]], 1), dtype=torch.float32)
        opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))
    elif args.fuse:
        raise SystemExit("--fuse needs -m/--model_path (Gaussian positions for the 3D ID render)")

    if args.labels_npy and Path(args.labels_npy).exists():
        labels = np.load(args.labels_npy)
    else:
        if xyz is None:
            raise SystemExit("need --labels_npy or -m/--model_path")
        labels = compute_view_labels(xyz, [(c, views[c.image_name]) for c in cameras])
    if labels.shape != (ids.shape[0], len(view_names)):
        raise ValueError(f"label matrix {labels.shape} does not match ids {ids.shape} / views {len(view_names)}")


    completion = {}
    if args.complete:
        if xyz is None:
            raise SystemExit("--complete needs -m/--model_path")
        from utils.consensus_grouping import complete_gaussian_ids

        ids, completion = complete_gaussian_ids(labels, ids, xyz.numpy(), opacity=opacity)
    mapping = masks_to_global(labels, ids, opacity=opacity)
    palette = distinct_colors(int(ids.max()) + 1)
    coarse_lut = None
    if args.coarse_ids_npy:
        coarse = np.load(args.coarse_ids_npy).astype(np.int64)
        ok = (ids >= 0) & (coarse >= 0)
        key = ids[ok] * (int(coarse.max()) + 1) + coarse[ok]
        uniq, cnt = np.unique(key, return_counts=True)
        part, obj = uniq // (int(coarse.max()) + 1), uniq % (int(coarse.max()) + 1)
        coarse_lut = np.full(int(ids.max()) + 2, -1, dtype=np.int64)  # last slot: -1 -> -1
        for pi in np.unique(part):  # majority object of each part
            sel = part == pi
            coarse_lut[pi] = obj[sel][np.argmax(cnt[sel])]
        coarse_palette = distinct_colors(int(coarse.max()) + 1)
        (Path(args.out_dir) / "coarse" / "vis").mkdir(parents=True, exist_ok=True)
    raw_palette = np.random.default_rng(0).uniform(0.15, 1.0, (4096, 3))  # per-view MCM colours (inconsistent)

    out = Path(args.out_dir)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    writer, font = None, None
    if args.video:
        from PIL import ImageFont

        font = ImageFont.truetype(FONT_PATH, max(14, args.video_width // 28))

    selected = set(args.views) if args.views else None
    per_view, max_label = {}, 0
    for v, (cam, name) in enumerate(zip(cameras, view_names)):
        if selected and name not in selected:
            continue
        local = views[name].mask_indices.numpy().astype(np.int64)
        if args.work_width and local.shape[1] > args.work_width:
            h = int(round(local.shape[0] * args.work_width / local.shape[1]))
            local = np.asarray(Image.fromarray(local.astype(np.int32)).resize((args.work_width, h), Image.NEAREST)).astype(np.int64)
        n_local = int(local.max()) + 1 if (local >= 0).any() else 0
        mg = mask_global_ids(mapping, v, n_local)
        rgb = None
        if args.fuse or args.video:
            rgb_path = next(p for p in (Path(args.source) / "images").iterdir() if p.stem == name)
            rgb = np.asarray(Image.open(rgb_path).convert("RGB").resize((local.shape[1], local.shape[0])))
        if args.fuse:
            from utils.view_masks import absorb_small_islands, fuse_view_ids, slic

            render = splat_id_map(xyz, ids, cam, *local.shape)
            global_map, st = fuse_view_ids(local, mg, render, superpixels=slic(rgb, args.superpixels),
                                           split_min_share=args.split_min_share, fill_holes=not args.no_fill,
                                           complete=args.complete)
            if args.min_island > 0:
                global_map = absorb_small_islands(global_map, int(args.min_island * global_map.size))
        else:
            global_map, st = raw_mask_ids(local, mg), {}
        encoded = encode(global_map, local)
        Image.fromarray(encoded).save(out / f"{name}.png")
        max_label = max(max_label, int(encoded[encoded != IGNORE].max(initial=0)))
        per_view[name] = {"mcm_masks": n_local, "object_ids": int(len(np.unique(global_map[global_map >= 0]))),
                          "unknown_px": float((global_map < 0).mean()), **st}
        vis = colorize(global_map, palette)
        if not args.no_vis:
            Image.fromarray(vis).save(out / "vis" / f"{name}.png")
        coarse_vis = None
        if coarse_lut is not None:
            coarse_map = coarse_lut[np.where(global_map >= 0, global_map, len(coarse_lut) - 1)]
            Image.fromarray(encode(coarse_map, local)).save(out / "coarse" / f"{name}.png")
            per_view[name]["coarse_ids"] = int(len(np.unique(coarse_map[coarse_map >= 0])))
            coarse_vis = colorize(coarse_map, coarse_palette)
            if not args.no_vis:
                Image.fromarray(coarse_vis).save(out / "coarse" / "vis" / f"{name}.png")
        if args.video and not name.startswith("test_"):
            w = args.video_width
            h = int(round(local.shape[0] * w / local.shape[1] / 2)) * 2
            panels = []
            items = [(rgb, "RGB"), (colorize(local, raw_palette), f"{args.mask_label} ({n_local}, per view)")]
            if coarse_vis is None:
                items.append((vis, f"Ours: consistent object IDs ({per_view[name]['object_ids']})"))
            else:
                items += [(vis, f"Ours: part level ({per_view[name]['object_ids']})"),
                          (coarse_vis, f"Ours: object level ({per_view[name]['coarse_ids']})")]
            for img, text in items:
                small = np.asarray(Image.fromarray(img).resize((w, h), Image.NEAREST)) / 255.0
                panels.append(label_panel(small, text, font))
            frame = np.concatenate(panels, axis=1)
            if writer is None:
                writer = FfmpegWriter(args.video, frame.shape[1], frame.shape[0], args.fps, 20)
            writer.write(frame)
    if writer is not None:
        writer.close()

    stats = np.array([[s["mcm_masks"], s["object_ids"], s["unknown_px"]] for s in per_view.values()])
    meta = {"num_views": len(per_view), "num_objects": int(ids.max()) + 1, "max_label": max_label,
            "encoding": {"background": 0, "object": "id+1", "ignore": IGNORE},
            "num_classes_required": max_label + 1, "mask_ids_npy": args.mask_ids_npy, "fused": args.fuse,
            "completed": args.complete, "completion_3d": completion,
            "mean_mcm_masks_per_view": float(stats[:, 0].mean()), "mean_object_ids_per_view": float(stats[:, 1].mean()),
            "mean_unknown_px": float(stats[:, 2].mean()), "per_view": per_view}
    (out / "object_mask_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "per_view"}))


if __name__ == "__main__":
    main()
