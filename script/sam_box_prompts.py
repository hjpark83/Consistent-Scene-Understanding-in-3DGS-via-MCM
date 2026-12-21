#!/usr/bin/env python3
"""
3D-guided SAM box prompts: whole-object hypotheses for objects that SAM's automatic mask generator
never segments in one piece (spiky / thin objects such as a Gundam model, whose AMG masks are all
single wings or limbs).

  1. Candidates: connected clusters of *touching* part groups (Gaussian kNN contact >= --min_contact
     of the smaller group), restricted to groups whose 3D extent is small compared to the scene
     (floors, walls and sofas are never candidates).
  2. Per view: the candidate's visible Gaussians are projected, their 1-99 percentile box is used
     as a SAM box prompt, and the best of SAM's multimask outputs is kept if its score >= --min_score.
  3. The prompted masks are appended to the view's AMG hierarchy masks (script/sam_hierarchy.py)
     and written as a new hierarchy directory in the same format.

The prompts only *propose* masks: whether the groups are joined is still decided by
utils/consensus_grouping.merge_by_containment (a tight mask must hold them in most views), so a
candidate cluster of two separate touching objects does not merge unless SAM itself returns one
mask holding both of them in most views.

  python script/sam_box_prompts.py -s data/sofa -m output/sofa/depth_aware \
      --hierarchy_dir output/sofa/sam_hierarchy --out_dir output/sofa/sam_hierarchy_prompted
  python script/object_level_ids.py -s data/sofa -m output/sofa/depth_aware \
      --hierarchy_dir output/sofa/sam_hierarchy_prompted
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.object_utils import load_cameras  # noqa: E402
from utils.consensus_grouping import NOT_VISIBLE  # noqa: E402
from utils.feature_lifting import ndc_to_pixel_indices, project_points_to_camera  # noqa: E402


def candidate_clusters(xyz, ids, opacity, max_extent=0.25, min_contact=0.02, min_pairs=20, k=8,
                       radius_factor=3.0, max_points=300_000, seed=0):
    """Clusters (>= 2 groups) of touching groups whose 3D extent is < max_extent x scene diagonal."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    G = int(ids.max()) + 1
    scene_diag = np.linalg.norm(np.percentile(xyz, 98, 0) - np.percentile(xyz, 2, 0))
    small = np.zeros(G, bool)
    for g in np.unique(ids[ids >= 0]):
        pts = xyz[ids == g]
        if len(pts) >= 50:
            small[g] = np.linalg.norm(np.percentile(pts, 98, 0) - np.percentile(pts, 2, 0)) < max_extent * scene_diag
    sel = np.nonzero((ids >= 0) & small[np.maximum(ids, 0)] & (opacity >= 0.3))[0]
    if len(sel) > max_points:
        sel = np.random.default_rng(seed).choice(sel, max_points, replace=False)
    if len(sel) < k + 1:
        return []
    dist, nn = cKDTree(xyz[sel]).query(xyz[sel], k=k + 1)
    radius = radius_factor * np.median(dist[:, 1])
    gi = np.repeat(ids[sel], k)
    gj = ids[sel][nn[:, 1:].reshape(-1)]
    ok = (dist[:, 1:].reshape(-1) <= radius) & (gi != gj)
    pairs = coo_matrix((np.ones(int(ok.sum())), (gi[ok], gj[ok])), shape=(G, G)).toarray()
    pairs = pairs + pairs.T
    size = np.bincount(ids[sel], minlength=G)
    contact = pairs / np.maximum(np.minimum(size[:, None], size[None, :]), 1)
    _, comp = connected_components((contact >= min_contact) & (pairs >= min_pairs), directed=False)
    clusters = [np.nonzero((comp == c) & small)[0] for c in np.unique(comp)]
    return [c for c in clusters if len(c) >= 2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--source", required=True)
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--ids", default="", help="Part-level IDs (default <model>/consensus/part_ids.npy)")
    p.add_argument("--hierarchy_dir", required=True, help="AMG masks from sam_hierarchy.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--checkpoint", default=str(Path.home() / ".cache/sam/sam_vit_h_4b8939.pth"))
    p.add_argument("--model_type", default="vit_h")
    p.add_argument("--max_extent", type=float, default=0.25, help="Candidate groups: 3D extent < this x scene diagonal")
    p.add_argument("--min_contact", type=float, default=0.02)
    p.add_argument("--min_score", type=float, default=0.85, help="Keep a prompted mask if SAM's IoU score >= this")
    p.add_argument("--min_points", type=int, default=50, help="Visible Gaussians needed to prompt in a view")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--dry_run", action="store_true", help="Only print the candidate clusters")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model = Path(args.model_path)
    cdir = model / "consensus"
    ids = np.load(args.ids or cdir / "part_ids.npy").astype(np.int64)
    views = json.loads((cdir / "view_labels.json").read_text())["views"]
    labels = np.load(cdir / "view_labels.npy", mmap_mode="r")
    vertex = PlyData.read(str(model / f"point_cloud/iteration_{args.iteration}/point_cloud.ply"))["vertex"]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], 1).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))
    clusters = candidate_clusters(xyz, ids, opacity, max_extent=args.max_extent, min_contact=args.min_contact)
    print("candidate clusters:", [c.tolist() for c in clusters], flush=True)
    if args.dry_run:
        return

    from segment_anything import SamPredictor, sam_model_registry

    predictor = SamPredictor(sam_model_registry[args.model_type](checkpoint=args.checkpoint).eval())
    cams = {c.image_name: c for c in load_cameras(args.source)}
    images = {f.stem: f for f in (Path(args.source) / "images").iterdir()}
    hdir, out = Path(args.hierarchy_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xyz_t = torch.tensor(xyz)
    members = [np.isin(ids, c) for c in clusters]
    for vi, name in enumerate(views):
        src = hdir / f"{name}.npz"
        if not src.exists() or (out / f"{name}.npz").exists():
            continue
        t = time.time()
        z = np.load(src)
        W, H = int(z["width"]), int(z["height"])
        ndc, _, valid = project_points_to_camera(xyz_t, cams[name])
        xi, yi = (a.numpy() for a in ndc_to_pixel_indices(ndc, W, H))
        visible = (np.asarray(labels[:, vi]) != NOT_VISIBLE) & valid.numpy()
        boxes = []
        for member in members:
            s = visible & member
            if s.sum() < args.min_points:
                continue
            x0, x1 = np.percentile(xi[s], [1, 99])
            y0, y1 = np.percentile(yi[s], [1, 99])
            px, py = 0.03 * (x1 - x0) + 2, 0.03 * (y1 - y0) + 2
            boxes.append([max(0, x0 - px), max(0, y0 - py), min(W - 1, x1 + px), min(H - 1, y1 + py)])
        prompted, scores = [], []
        if boxes:
            img = Image.open(images[name]).convert("RGB").resize((W, H), Image.BILINEAR)
            predictor.set_image(np.asarray(img))
            with torch.no_grad():
                for box in boxes:
                    masks, sc, _ = predictor.predict(box=np.asarray(box), multimask_output=True)
                    k = int(np.argmax(sc))
                    if sc[k] >= args.min_score:
                        prompted.append(masks[k])
                        scores.append(float(sc[k]))
        amg = np.unpackbits(z["masks"], axis=-1)[..., :W].astype(bool).reshape(-1, H, W)
        seg = np.concatenate([amg, np.stack(prompted)]) if prompted else amg
        tmp = out / f"{name}.tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, masks=np.packbits(seg, axis=-1), width=W, height=H,
                            area=seg.reshape(len(seg), -1).sum(1).astype(np.int64),
                            num_amg=len(amg), prompt_scores=np.array(scores, np.float32))
        tmp.rename(out / f"{name}.npz")
        print(f"[{vi + 1}/{len(views)}] {name}: +{len(prompted)}/{len(boxes)} prompted masks, {time.time() - t:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
