#!/usr/bin/env python3
"""
CPU test for utils/consensus_grouping.py on a synthetic multi-view scene in
which one object is over-segmented (split in two) in every other view.

Run:  python tests/test_consensus_cpu.py
"""
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from test_lifting_cpu import synthetic_scene  # noqa: E402
from utils.consensus_grouping import compute_view_labels, mask_consensus_grouping, masks_to_global  # noqa: E402


def purity_and_completeness(pred, truth):
    """Each predicted ID is mostly one object (purity); each object is mostly one ID (completeness)."""
    valid = pred >= 0
    purity = np.mean([np.bincount(truth[valid & (pred == p)]).max() / (valid & (pred == p)).sum()
                      for p in np.unique(pred[valid])])
    completeness = np.mean([np.bincount(pred[valid & (truth == t)]).max() / (valid & (truth == t)).sum()
                            for t in np.unique(truth)])
    return purity, completeness


def main():
    points, cameras, views = synthetic_scene(num_views=12, width=128, height=96, num_points=8000, seed=3, surface=True)
    # Ground-truth object of each point = nearest sphere center (same generator as synthetic_scene).
    centers = np.array([[0, 0, 0], [1.2, 0, 0.3], [-1.0, 0.2, -0.4], [0.1, -0.9, 0.8]])
    rng = np.random.default_rng(3)
    truth = rng.integers(0, len(centers), size=8000)

    entries = [(cam, views[cam.image_name]) for cam in cameras]
    labels = compute_view_labels(points, entries)
    ids, info, _ = mask_consensus_grouping(labels, threshold=0.5, min_covisible=10)
    purity, completeness = purity_and_completeness(ids, truth)
    print(f"mask average-linkage: ids={info['final_ids']} assigned={(ids >= 0).mean():.3f} "
          f"purity={purity:.3f} completeness={completeness:.3f}")
    assert purity > 0.9, purity
    assert completeness > 0.9, completeness  # the split object must not be fragmented

    # 2D masks: both halves of the split object in odd views map to the same 3D ID.
    mapping = masks_to_global(labels, ids)
    for v in range(1, len(cameras), 2):
        if (v, 0) in mapping and (v, 1) in mapping:
            assert mapping[(v, 0)] == mapping[(v, 1)], f"view {v}: split halves got different IDs"
    print("[ok] consensus grouping recovers objects despite per-view over-segmentation")



def test_complete_gaussian_ids():
    from utils.consensus_grouping import complete_gaussian_ids, vote_unassigned_from_masks

    # 6 Gaussians, 3 views. Masks: view0 {0:[g0,g1,g2], 1:[g3,g4]}, view1 {0:[g0,g2], 1:[g3,g4,g5]}, view2 nothing.
    labels = np.full((6, 3), -1, dtype=np.int16)
    labels[[0, 1, 2], 0] = 0
    labels[[3, 4], 0] = 1
    labels[[0, 2], 1] = 0
    labels[[3, 4, 5], 1] = 1
    labels[1, 2] = -2  # not visible
    ids = np.array([7, -1, 7, 3, 3, -1])
    mapping = {(0, 0): 7, (0, 1): 3, (1, 0): 7, (1, 1): 3}
    voted = vote_unassigned_from_masks(labels, ids, mapping)
    assert voted.tolist() == [7, 7, 7, 3, 3, 3], voted
    # a Gaussian never inside a mapped mask is filled from its 3D neighbours
    xyz = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [5, 0, 0], [5.1, 0, 0], [5.05, 0.05, 0]], dtype=np.float32)
    labels2 = labels.copy()
    labels2[5] = -1
    done, info = complete_gaussian_ids(labels2, ids, xyz, k=2)
    assert (done >= 0).all() and done[5] == 3 and done[1] == 7, done
    assert info["filled_by_mask_vote"] > 0 and info["filled_by_knn"] > 0, info
    print("[ok] unassigned Gaussians completed by mask vote, then kNN")


if __name__ == "__main__":
    main()
    test_complete_gaussian_ids()
