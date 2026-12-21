#!/usr/bin/env python3
"""
CPU test: the cached HierarchicalMaskMerger produces exactly the same merged
regions as the baseline implementation (git tag `baseline-icpr`).

Run:  python tests/test_mcm_merge_cpu.py
"""
import importlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from segmentation.feature_field_pipeline import HierarchicalMaskMerger, MaskRegion, _compute_bbox  # noqa: E402


def load_baseline_merger():
    try:
        source = subprocess.check_output(
            ["git", "show", "baseline-icpr:segmentation/feature_field_pipeline.py"], cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL).decode()
    except Exception:
        return None
    tmp = Path(tempfile.mkdtemp())
    pkg = tmp / "baseline_segmentation"
    shutil.copytree(REPO_ROOT / "segmentation", pkg)
    (pkg / "feature_field_pipeline.py").write_text(source)
    (pkg / "__init__.py").write_text("")
    sys.path.insert(0, str(tmp))
    module = importlib.import_module("baseline_segmentation.feature_field_pipeline")
    return module.HierarchicalMaskMerger, module.MaskRegion


def random_scene(seed, h=90, w=120, n_objects=7, n_masks=45):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    obj_map = np.zeros((h, w), dtype=np.int64)
    depth = np.full((h, w), 0.9, dtype=np.float32)
    protos = rng.normal(size=(n_objects + 1, 24))
    for o in range(1, n_objects + 1):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(8, 30), rng.uniform(8, 40)
        inside = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        obj_map[inside] = o
        depth[inside] = rng.uniform(0.1, 0.8)
    masks, feats = [], []
    for _ in range(n_masks):
        o = rng.integers(0, n_objects + 1)
        region = obj_map == o
        if region.sum() < 30:
            continue
        kind = rng.random()
        if kind < 0.5:  # fragment: object ∩ random rectangle
            y0, x0 = rng.integers(0, h - 5), rng.integers(0, w - 5)
            frag = region.copy()
            box = np.zeros_like(frag)
            box[y0:y0 + rng.integers(10, 50), x0:x0 + rng.integers(10, 60)] = True
            frag &= box
        elif kind < 0.8:  # whole object
            frag = region
        else:  # overlapping blob crossing objects
            cy, cx = rng.uniform(0, h), rng.uniform(0, w)
            frag = ((yy - cy) / 10) ** 2 + ((xx - cx) / 14) ** 2 <= 1
        if frag.sum() < 20:
            continue
        masks.append(frag.astype(bool))
        feats.append(torch.tensor(protos[o] + rng.normal(scale=0.4, size=24), dtype=torch.float32))
    edge = np.abs(np.gradient(obj_map.astype(np.float32))[0]) + np.abs(np.gradient(obj_map.astype(np.float32))[1])
    edge = (edge / max(edge.max(), 1e-6) * 0.8 + rng.random((h, w)) * 0.2).astype(np.float32)
    grad = np.hypot(*np.gradient(depth)).astype(np.float32)
    grad /= max(grad.max(), 1e-6)
    return masks, feats, edge, depth, grad


def build(region_cls, masks, feats, depth):
    return [region_cls(mask=m, feature=f, area=int(m.sum()), bbox=_compute_bbox(m), region_id=i,
                       source_ids=[i], mean_depth=float(depth[m].mean())) for i, (m, f) in enumerate(zip(masks, feats))]


CONFIGS = [
    dict(merge_score_threshold=0.35, depth_diff_threshold=0.3, depth_weight=0.2, depth_boundary_weight=0.1),
    dict(merge_score_threshold=0.55, depth_diff_threshold=0.2, depth_weight=0.2, depth_boundary_weight=0.1,
         boundary_reduction="percentile"),
    dict(merge_score_threshold=0.2, depth_diff_threshold=None, depth_weight=0.0, adjacency_dilation=0,
         enable_containment_merge=False, boundary_reduction="max"),
    dict(merge_score_threshold=0.3, depth_diff_threshold=0.5, depth_weight=0.3, adjacency_dilation=3,
         min_contact_ratio=0.05, max_bbox_gap=2),
]


def main():
    baseline = load_baseline_merger()
    if baseline is None:
        print("[skip] baseline-icpr tag not available")
        return
    BaseMerger, BaseRegion = baseline
    total_merges = 0
    t_old = t_new = 0.0
    for seed in range(12):
        masks, feats, edge, depth, grad = random_scene(seed)
        for cfg in CONFIGS:
            common = dict(feature_sim_threshold=0.0, edge_strength_threshold=1.0, edge_penalty=0.2,
                          adjacency_dilation=cfg.get("adjacency_dilation", 2),
                          min_contact_ratio=cfg.get("min_contact_ratio", 0.01), max_merge_iterations=1000,
                          depth_boundary_threshold=1.0, depth_affinity_sigma2=0.05,
                          max_bbox_gap=cfg.get("max_bbox_gap", 4), feature_weight=0.5,
                          boundary_reduction=cfg.get("boundary_reduction", "mean"),
                          enable_containment_merge=cfg.get("enable_containment_merge", True),
                          merge_score_threshold=cfg["merge_score_threshold"],
                          depth_diff_threshold=cfg["depth_diff_threshold"], depth_weight=cfg["depth_weight"],
                          depth_boundary_weight=cfg.get("depth_boundary_weight", 0.0))
            use_depth = cfg["depth_diff_threshold"] is not None
            t = time.time()
            old = BaseMerger(**common).merge(build(BaseRegion, masks, feats, depth), edge,
                                             depth if use_depth else None, grad if use_depth else None)
            t_old += time.time() - t
            t = time.time()
            new = HierarchicalMaskMerger(**common).merge(build(MaskRegion, masks, feats, depth), edge,
                                                         depth if use_depth else None, grad if use_depth else None)
            t_new += time.time() - t
            assert len(old) == len(new), (seed, cfg, len(old), len(new))
            for r_old, r_new in zip(old, new):
                assert r_old.source_ids == r_new.source_ids, (seed, cfg)
                assert np.array_equal(r_old.mask, r_new.mask)
                assert torch.equal(r_old.feature, r_new.feature)
            total_merges += len(masks) - len(new)
    print(f"[ok] cached merger == baseline on 12 scenes x {len(CONFIGS)} configs ({total_merges} merges); "
          f"time baseline {t_old:.1f}s -> cached {t_new:.1f}s")


if __name__ == "__main__":
    main()
