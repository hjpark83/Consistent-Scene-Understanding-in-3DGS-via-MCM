#!/usr/bin/env python3
"""
Export object-wise, view-consistent feature / ID models for a standard 3DGS viewer.

Every Gaussian carries the feature of its 3D object, so an object renders as one
identical feature from every viewpoint (consistency holds by construction in 3D,
not by 2D post-processing):

  * object prototype = area-weighted mean of L2-normalised DINO mask features of
    all 2D masks (all views) mapped to the object (majority 3D ID of the mask);
  * unassigned Gaussians inherit the majority ID of their 3D nearest neighbours;
  * <out>/feature_viewer_model : RGB = PCA of object prototypes (semantic colours)
    <out>/id_viewer_model      : RGB = distinct colour per object ID
    Both PLYs keep `mask_id` and replace `dino_*` with the object prototype.

  python script/export_object_viewer_model.py -s data/lerf/ramen -m output/lerf/ramen/depth_aware \
      --feature_field_dir output/lerf/ramen/feature_field --mask_ids_npy ids.npy \
      [--labels_npy view_labels.npy] --output_root output/lerf/ramen/object_viewer
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from segmentation import load_feature_field_directory  # noqa: E402
from utils.consensus_grouping import compute_view_labels, fill_unassigned_by_knn, masks_to_global  # noqa: E402
from utils.object_utils import distinct_colors, load_cameras, object_prototypes, pca_colors, rgb_to_sh  # noqa: E402


def copy_viewer_sidecar_files(source_model, output_model):
    """cameras.json / input.ply / cfg_args (with the new model_path) so 3DGS viewers open the exported model."""
    source_model, output_model = Path(source_model), Path(output_model)
    output_model.mkdir(parents=True, exist_ok=True)
    for name in ("cameras.json", "input.ply"):
        if (source_model / name).exists():
            shutil.copy2(source_model / name, output_model / name)
    if (source_model / "cfg_args").exists():
        text = re.sub(r"model_path='[^']*'", f"model_path='{output_model}'", (source_model / "cfg_args").read_text())
        (output_model / "cfg_args").write_text(text)


def write_ply(src_vertex, rgb, ids, prototypes_per_gaussian, path):
    names = [p.name for p in src_vertex.properties if not p.name.startswith("dino_") and p.name != "mask_id"]
    dtype = [(n, src_vertex.data.dtype.fields[n][0]) for n in names]
    dtype += [("mask_id", "i4")] + [(f"dino_{i}", "f4") for i in range(prototypes_per_gaussian.shape[1])]
    out = np.empty(src_vertex.count, dtype=dtype)
    for n in names:
        out[n] = np.asarray(src_vertex[n])
    sh = rgb_to_sh(rgb.astype(np.float32))
    for c in range(3):
        out[f"f_dc_{c}"] = sh[:, c]
    for n in names:
        if n.startswith("f_rest_"):
            out[n] = 0.0
    out["mask_id"] = ids.astype(np.int32)
    for i in range(prototypes_per_gaussian.shape[1]):
        out[f"dino_{i}"] = prototypes_per_gaussian[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(out, "vertex")]).write(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--source", required=True)
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--feature_field_dir", required=True)
    parser.add_argument("--mask_ids_npy", default="", help="Per-Gaussian IDs (default: PLY mask_id)")
    parser.add_argument("--labels_npy", default="", help="view_labels.npy from assign_consensus_ids.py")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--no_fill_unassigned", action="store_true")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    src_ply = Path(args.model_path) / f"point_cloud/iteration_{args.iteration}/point_cloud.ply"
    vertex = PlyData.read(str(src_ply))["vertex"]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    ids = np.load(args.mask_ids_npy).astype(np.int64) if args.mask_ids_npy else np.asarray(vertex["mask_id"]).astype(np.int64)
    if ids.shape[0] != xyz.shape[0]:
        raise ValueError(f"{ids.shape[0]} IDs for {xyz.shape[0]} Gaussians")

    views = load_feature_field_directory(Path(args.feature_field_dir))
    cameras = [c for c in load_cameras(args.source) if c.image_name in views]
    view_names = [c.image_name for c in cameras]
    if args.labels_npy and Path(args.labels_npy).exists():
        labels = np.load(args.labels_npy)
    else:
        labels = compute_view_labels(torch.from_numpy(xyz), [(c, views[c.image_name]) for c in cameras])

    assigned_before = float((ids >= 0).mean())
    if not args.no_fill_unassigned:
        ids = fill_unassigned_by_knn(xyz, ids)
    num_ids = int(ids.max()) + 1
    mapping = masks_to_global(labels, ids)
    protos, has_proto = object_prototypes(views, view_names, mapping, num_ids)

    feature_rgb = pca_colors(protos, has_proto)
    id_rgb = distinct_colors(num_ids)
    gaussian_protos = np.where(ids[:, None] >= 0, protos[np.clip(ids, 0, None)], 0.0).astype(np.float32)
    gray = np.array([0.3, 0.3, 0.3], dtype=np.float32)

    out_root = Path(args.output_root)
    for name, palette in (("feature_viewer_model", feature_rgb), ("id_viewer_model", id_rgb)):
        model_dir = out_root / name
        copy_viewer_sidecar_files(args.model_path, model_dir)
        rgb = np.where(ids[:, None] >= 0, palette[np.clip(ids, 0, None)], gray)
        write_ply(vertex, rgb, ids, gaussian_protos, model_dir / f"point_cloud/iteration_{args.iteration}/point_cloud.ply")

    sizes = np.bincount(ids[ids >= 0], minlength=num_ids)
    meta = {
        "source_ply": str(src_ply), "mask_ids": args.mask_ids_npy or "ply:mask_id",
        "num_gaussians": int(xyz.shape[0]), "num_objects": num_ids,
        "assigned_before_fill": assigned_before, "assigned_after_fill": float((ids >= 0).mean()),
        "objects": [{"id": i, "gaussians": int(sizes[i]), "has_prototype": bool(has_proto[i]),
                     "feature_rgb": [round(float(x), 4) for x in feature_rgb[i]],
                     "id_rgb": [round(float(x), 4) for x in id_rgb[i]]} for i in range(num_ids)],
    }
    (out_root / "object_viewer_metadata.json").write_text(json.dumps(meta, indent=2))
    np.save(out_root / "object_prototypes.npy", protos)
    print(f"exported {num_ids} objects; assigned {assigned_before:.3f} -> {meta['assigned_after_fill']:.3f}; "
          f"{int(has_proto.sum())} with prototypes -> {out_root}")


if __name__ == "__main__":
    main()
