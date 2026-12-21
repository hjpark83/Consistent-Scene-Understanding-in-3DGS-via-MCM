#!/usr/bin/env python3
"""
Object-level 3D IDs from part-level consensus IDs + multi-granularity SAM masks
(script/sam_hierarchy.py). Groups that one tight SAM mask holds together in most views are
merged (utils/consensus_grouping.merge_by_containment): clusters of keyboard keys
become the keyboard. This is a coarser level than the part-level IDs (a bowl and the food in it
become one object when SAM's whole-object masks hold them together), so it is written next to
mask_ids.npy instead of replacing it.

  python script/object_level_ids.py -s data/office_desk -m output/office_desk/depth_aware \
      --hierarchy_dir output/office_desk/sam_hierarchy
  -> <model>/consensus/part_ids.npy    part level: mask_ids + fragment repair (half a saucer, key clusters)
     <model>/consensus/object_ids.npy  object level: whole-object masks (keyboard, bowl with its contents)
     (+ .json with the merge logs)
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.object_utils import load_cameras  # noqa: E402
from utils.consensus_grouping import hierarchy_overlaps, merge_by_containment  # noqa: E402


class LazyMasks:
    """Iterates the per-view SAM hierarchy files, unpacking one view at a time."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __iter__(self):
        for f in self.files:
            z = np.load(f)
            W, H = int(z["width"]), int(z["height"])
            yield np.unpackbits(z["masks"], axis=-1)[..., :W].astype(bool).reshape(-1, H, W)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source", required=True)
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--hierarchy_dir", required=True)
    p.add_argument("--ids_in", default="", help="default <model>/consensus/mask_ids.npy")
    p.add_argument("--out_dir", default="", help="default <model>/consensus")
    p.add_argument("--fragment_iou", type=float, default=0.6,
                   help="Part level: only join groups when one is a fragment (no SAM mask with IoU >= this)")
    p.add_argument("--member_cover", type=float, default=0.6)
    p.add_argument("--tight", type=float, default=0.7)
    p.add_argument("--rho", type=float, default=0.6,
                   help="Join when together in more than this fraction of the views that see both (a clear majority: "
                        "rates near 0.5 are view noise, real parts score > 0.7)")
    p.add_argument("--object_rho", type=float, default=0.7,
                   help="Same for the object level. Its 0.6-0.7 band holds both tiny fragments and contents "
                        "joined to their container (a toy standing in a basket, 0.61), so it asks for 0.7")
    p.add_argument("--visibility_labels", default="",
                   help="Label matrix used only for visibility here (e.g. one computed with a splatted z-buffer, "
                        "which hides the half of a saucer behind a bowl); default consensus/view_labels.npy")
    p.add_argument("--cache", default="", help="Pickle the per-view overlaps here and reuse them")
    p.add_argument("--min_views", type=int, default=3)
    p.add_argument("--max_mask_frac", type=float, default=0.5,
                   help="Ignore SAM masks larger than this fraction of the image (floor/wall/scene-level masks)")
    args = p.parse_args()

    model = Path(args.model_path)
    cdir = model / "consensus"
    ids = np.load(args.ids_in or cdir / "mask_ids.npy").astype(np.int64)
    labels = np.load(args.visibility_labels or cdir / "view_labels.npy", mmap_mode="r")
    views = json.loads((cdir / "view_labels.json").read_text())["views"]
    vertex = PlyData.read(str(model / f"point_cloud/iteration_{args.iteration}/point_cloud.ply"))["vertex"]
    xyz = torch.tensor(np.stack([vertex["x"], vertex["y"], vertex["z"]], 1), dtype=torch.float32)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))
    cams = {c.image_name: c for c in load_cameras(args.source)}
    hdir = Path(args.hierarchy_dir)
    keep = [i for i, v in enumerate(views) if (hdir / f"{v}.npz").exists()]
    if not keep:
        raise SystemExit(f"no SAM hierarchy files in {hdir}")

    class Filtered(LazyMasks):
        def __iter__(self):
            for m in super().__iter__():
                frac = m.reshape(m.shape[0], -1).mean(1)
                yield m[frac <= args.max_mask_frac]

    t = time.time()
    cache = Path(args.cache) if args.cache else None
    key = {"keep": keep, "ids": str(args.ids_in), "vis": args.visibility_labels, "max_mask_frac": args.max_mask_frac}
    if cache and cache.exists() and pickle.load(open(cache, "rb"))["key"] == key:
        overlaps = pickle.load(open(cache, "rb"))["overlaps"]
    else:
        overlaps = hierarchy_overlaps(xyz, ids, opacity, np.asarray(labels[:, keep]), [cams[views[i]] for i in keep],
                                      Filtered([hdir / f"{views[i]}.npz" for i in keep]))
        if cache:
            pickle.dump({"key": key, "overlaps": overlaps}, open(cache, "wb"))
    t_ov = time.time() - t
    dst = Path(args.out_dir) if args.out_dir else cdir
    dst.mkdir(parents=True, exist_ok=True)
    common = dict(rho=args.rho, min_views=args.min_views, member_cover=args.member_cover, tight=args.tight)
    part, part_info = merge_by_containment(overlaps, ids, fragment_iou=args.fragment_iou, **common)
    # Object level starts from the repaired part level; overlaps are additive over groups.
    lut = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
    ok = (ids >= 0) & (part >= 0)
    lut[ids[ok]] = part[ok]
    G2 = int(part.max()) + 1
    coarse_ov = []
    for o in overlaps:
        rows = np.nonzero(lut >= 0)[0]
        inter = np.zeros((G2, o["inter"].shape[1]))
        np.add.at(inter, lut[rows], o["inter"][rows])
        coarse_ov.append({"inter": inter, "msize": o["msize"],
                          "gsize": np.bincount(lut[rows], weights=o["gsize"][rows], minlength=G2),
                          "count": np.bincount(lut[rows], weights=o["count"][rows], minlength=G2).astype(np.int64)})
    obj, obj_info = merge_by_containment(coarse_ov, part, **{**common, "rho": args.object_rho})
    obj = np.where(part >= 0, obj, -1)
    for name, arr, info in [("part_ids", part, part_info), ("object_ids", obj, obj_info)]:
        np.save(dst / f"{name}.npy", arr)
        meta = {"views_with_hierarchy": len(keep), "views": len(views), "overlap_seconds": round(t_ov, 1),
                "fragment_iou": args.fragment_iou if name == "part_ids" else None, **common,
                "rho": args.rho if name == "part_ids" else args.object_rho, **info}
        (dst / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(name, json.dumps({k: v for k, v in info.items() if k != "merge_log"}))
        for a, b, r in info["merge_log"]:
            print(f"  merge {a:4d} <- {b:4d}  together rate {r:.2f}")

if __name__ == "__main__":
    main()
