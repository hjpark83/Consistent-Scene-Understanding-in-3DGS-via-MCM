"""CPU tests for utils.consensus_grouping.merge_by_containment.  Run: python tests/test_containment_cpu.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.consensus_grouping import merge_by_containment  # noqa: E402

# Gaussian-level toy scene. Groups (part-level 3D IDs):
#   0,1,2 clusters of keyboard keys, 3 spacebar (has a crisp mask of its own)
#   4 box lying on the keyboard (only half of it inside the keyboard mask)
#   5 bowl, 6 noodles, 7 egg       (SAM's whole-bowl mask holds all three)
#   8 bottle, 9 cup                (union mask only in 2 of 8 views)
SIZES = {0: 100, 1: 100, 2: 100, 3: 40, 4: 120, 5: 300, 6: 150, 7: 80, 8: 200, 9: 80}


def build(num_views=8, union_views=2, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.concatenate([np.full(n, g) for g, n in SIZES.items()])
    idx = {g: np.nonzero(ids == g)[0] for g in SIZES}
    overlaps = []
    for v in range(num_views):
        masks = [np.concatenate([idx[0], idx[1], idx[2], idx[3], idx[4][:50]])]  # keyboard (+ part of the box)
        masks += [idx[3], idx[4]]                                                  # spacebar, box
        masks += [idx[g][i * 25:(i + 1) * 25] for g in (0, 1, 2) for i in range(4)]  # single keys
        masks += [idx[5], idx[6], idx[7], np.concatenate([idx[5], idx[6], idx[7]])]  # bowl, noodles, egg, whole bowl
        masks += [idx[8], idx[9]] if v >= union_views else [np.concatenate([idx[8], idx[9]])]
        G, K = max(SIZES) + 1, len(masks)
        inter = np.zeros((G, K))
        for k, m in enumerate(masks):
            keep = m[rng.random(m.size) > 0.03]
            inter[:, k] = np.bincount(ids[keep], minlength=G)
        msize = inter.sum(0)
        gsize = np.bincount(ids, minlength=G).astype(float)
        overlaps.append({"inter": inter, "gsize": gsize, "msize": msize, "count": gsize.astype(int)})
    return ids, overlaps


def same(out, ids, a, b):
    return out[ids == a][0] == out[ids == b][0]


def test_object_level():
    ids, overlaps = build()
    out, info = merge_by_containment(overlaps, ids)
    for a, b in [(0, 1), (1, 2), (0, 3)]:
        assert same(out, ids, a, b), ("keyboard parts must merge", a, b, info["merge_log"])
    for a, b in [(5, 6), (5, 7)]:
        assert same(out, ids, a, b), ("whole-bowl mask holds bowl + food in every view", a, b)
    for a, b in [(0, 4), (8, 9), (0, 5)]:
        assert not same(out, ids, a, b), (a, b, info["merge_log"])


def test_union_mask_in_majority_merges():
    ids, overlaps = build(union_views=6)
    out, _ = merge_by_containment(overlaps, ids)
    assert same(out, ids, 8, 9)


def test_fragment_repair_part_level():
    ids, overlaps = build()
    out, info = merge_by_containment(overlaps, ids, fragment_iou=0.6)
    assert same(out, ids, 0, 1) and same(out, ids, 1, 2), ("key clusters are fragments", info["merge_log"])
    for a, b in [(0, 3), (5, 6), (5, 7), (6, 7), (0, 4), (8, 9)]:
        assert not same(out, ids, a, b), ("objects with a mask of their own stay apart", a, b, info["merge_log"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
