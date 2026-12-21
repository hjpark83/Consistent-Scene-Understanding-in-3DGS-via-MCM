#!/usr/bin/env python3
"""
Assign cross-view consistent 3D object IDs to a trained model by 3D consensus
grouping of every view's MCM masks (utils/consensus_grouping.mask_consensus_grouping).

Outputs (model dir):
  consensus/mask_ids.npy (every Gaussian assigned unless --no_complete; raw result in mask_ids_raw.npy),
  view_labels.npy (cache), stats.json
  default (non-destructive):  consensus/point_cloud.consensus_ids.ply, consensus/mask_id_mapping_iter_<it>.json
  --overwrite_point_cloud:    point_cloud/iteration_<it>/point_cloud.ply and mask_id_mapping_iter_<it>.json
                              are replaced (originals kept as *.bak) so viewers / edit_objects.py use the new IDs

  python script/assign_consensus_ids.py -s data/lerf/ramen -m output/lerf/ramen/depth_aware \
      --feature_field_dir output/lerf/ramen/feature_field --overwrite_point_cloud

Two stages: mask average-linkage at a strict --tau gives a fine grouping (objects that touch
in a few views stay apart), then merge_by_view_votes joins fine groups that the majority of
views segment as one mask (--vote_rho 0.5), which merges over-segmented parts but not two
objects that SAM lumps together only occasionally. --tau 0.1 --vote_rho 0 = old single stage.
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from segmentation import load_feature_field_directory  # noqa: E402
from utils.object_utils import id_stats, load_cameras  # noqa: E402
from utils.consensus_grouping import (complete_gaussian_ids, compute_view_labels, mask_consensus_grouping,  # noqa: E402
                                      masks_to_global, merge_by_view_votes, occluder_radii)


def write_ply_with_ids(src_path, dst_path, ids):
    ply = PlyData.read(str(src_path))
    vertex = ply["vertex"]
    names = [p.name for p in vertex.properties if p.name != "mask_id"]
    dtype = [(n, vertex.data.dtype.fields[n][0]) for n in names] + [("mask_id", "i4")]
    out = np.empty(vertex.count, dtype=dtype)
    for n in names:
        out[n] = np.asarray(vertex[n])
    out["mask_id"] = ids.astype(np.int32)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(out, "vertex")], text=ply.text).write(str(dst_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--source", required=True)
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--feature_field_dir", required=True)
    parser.add_argument("--tau", type=float, default=0.5,
                        help="Average-linkage threshold on mask affinity (stage 1, fine grouping)")
    parser.add_argument("--vote_rho", type=float, default=0.5,
                        help="Stage 2: merge groups that >= this fraction of co-segmenting views put in one mask "
                             "(0 = off)")
    parser.add_argument("--vote_min_views", type=int, default=3)
    parser.add_argument("--occluder_sigma", type=float, default=0.0,
                        help="Splat each Gaussian (sigma x middle scale) into the visibility z-buffer instead of its "
                             "center only: ~halves occlusion leakage, but on ramen it currently lowers LERF IoU "
                             "(the leaked labels glued pork/noodles), so it is off by default (0)")
    parser.add_argument("--min_covisible", type=int, default=20)
    parser.add_argument("--max_points", type=int, default=300_000)
    parser.add_argument("--min_votes", type=int, default=2)
    parser.add_argument("--exclude_views", default="", help="Regex of image names to leave out (e.g. '^test_')")
    parser.add_argument("--zbuffer_abs_tolerance", type=float, default=0.02)
    parser.add_argument("--zbuffer_rel_tolerance", type=float, default=0.03)
    parser.add_argument("--overwrite_point_cloud", action="store_true")
    parser.add_argument("--no_complete", action="store_true",
                        help="Keep unassigned Gaussians at -1 (default: fill them by 2D-mask vote, then 3D kNN)")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Path(args.model_path)
    ply_path = model / f"point_cloud/iteration_{args.iteration}/point_cloud.ply"
    vertex = PlyData.read(str(ply_path))["vertex"]
    xyz = torch.tensor(np.stack([vertex["x"], vertex["y"], vertex["z"]], 1), dtype=torch.float32)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))

    views = load_feature_field_directory(Path(args.feature_field_dir))
    exclude = re.compile(args.exclude_views) if args.exclude_views else None
    cameras = [c for c in load_cameras(args.source)
               if c.image_name in views and not (exclude and exclude.search(c.image_name))]
    view_names = [c.image_name for c in cameras]

    out_dir = model / "consensus"
    out_dir.mkdir(parents=True, exist_ok=True)
    label_path = out_dir / "view_labels.npy"
    label_meta = out_dir / "view_labels.json"
    meta = {"views": view_names, "num_gaussians": int(xyz.shape[0]), "ply_mtime": ply_path.stat().st_mtime,
            "zbuffer": [args.zbuffer_abs_tolerance, args.zbuffer_rel_tolerance]}
    if args.occluder_sigma > 0:
        meta["occluder_sigma"] = args.occluder_sigma
    t0 = time.time()
    if label_path.exists() and label_meta.exists() and json.loads(label_meta.read_text()) == meta:
        labels = np.load(label_path)
    else:
        radius = None
        if args.occluder_sigma > 0:
            scales = np.stack([np.asarray(vertex[f"scale_{i}"]) for i in range(3)], 1)
            radius = occluder_radii(scales, opacity, sigma=args.occluder_sigma)
        labels = compute_view_labels(xyz.to(device), [(c, views[c.image_name]) for c in cameras],
                                     args.zbuffer_abs_tolerance, args.zbuffer_rel_tolerance, occluder_radius=radius)
        np.save(label_path, labels)
        label_meta.write_text(json.dumps(meta))
    t_labels = time.time() - t0

    ids, info, _ = mask_consensus_grouping(labels, threshold=args.tau, weights=opacity,
                                           min_covisible=args.min_covisible, max_points=args.max_points,
                                           min_votes=args.min_votes)
    if args.vote_rho > 0:
        ids, vote_info = merge_by_view_votes(labels, ids, weights=opacity, rho=args.vote_rho,
                                             min_views=args.vote_min_views)
        info.update({"vote_rho": args.vote_rho, **{f"vote_{k}": v for k, v in vote_info.items()}})
    completion = {}
    if not args.no_complete:
        np.save(out_dir / "mask_ids_raw.npy", ids)  # before completion (-1 = unassigned)
        ids, completion = complete_gaussian_ids(labels, ids, xyz.numpy(), opacity=opacity)
    mapping = masks_to_global(labels, ids, opacity=opacity)
    np.save(out_dir / "mask_ids.npy", ids)

    stats = {"tau": args.tau, "views": len(view_names), "excluded": args.exclude_views,
             "label_seconds": round(t_labels, 1), "total_seconds": round(time.time() - t0, 1),
             **info, **id_stats(ids, opacity), "completion": completion}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    mapping_payload = {
        "iteration": args.iteration, "method": "consensus_mask_linkage",
        "feature_field_dir": args.feature_field_dir, "point_cloud": str(ply_path),
        "view_image_names": view_names,
        "local_to_global_map": [{"view_idx": v, "local_mask_id": m, "global_mask_id": g}
                                for (v, m), g in sorted(mapping.items())],
        "global_mask_count": int(ids.max()) + 1,
        "unique_mask_ids": int(len(np.unique(ids[ids >= 0]))),
        "assigned_gaussians": int((ids >= 0).sum()),
        "consensus": stats,
    }
    mapping_name = f"mask_id_mapping_iter_{args.iteration}.json"
    if args.overwrite_point_cloud:
        # Replace the model's IDs (render/edit scripts read these); keep backups of the originals.
        for src in (ply_path, model / mapping_name):
            backup = src.with_name(src.name + ".bak")
            if src.exists() and not backup.exists():
                shutil.copy2(src, backup)
        write_ply_with_ids(ply_path, ply_path, ids)
        (model / mapping_name).write_text(json.dumps(mapping_payload, indent=2))
    else:
        # Non-destructive: everything goes to <model>/consensus/.
        write_ply_with_ids(ply_path, out_dir / "point_cloud.consensus_ids.ply", ids)
        (out_dir / mapping_name).write_text(json.dumps(mapping_payload, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
