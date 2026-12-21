"""CPU tests for utils.consensus_grouping.merge_by_view_votes.  Run: python tests/test_view_votes_cpu.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.consensus_grouping import NO_MASK, NOT_VISIBLE, merge_by_view_votes  # noqa: E402


def scene(num_views=10, per_group=200, together_egg=8, together_bottle_cup=3, seed=0):
    """
    Fine groups: 0/1 = two parts of one egg (one mask in `together_egg` views, split otherwise),
    2/3 = bottle and cup (one union mask in `together_bottle_cup` views, separate otherwise),
    4 = table (always its own mask). Each view also leaks 5% of the points to a wrong mask.
    """
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(5), per_group)
    labels = np.full((groups.size, num_views), NO_MASK, dtype=np.int16)
    for v in range(num_views):
        egg = [0, 0] if v < together_egg else [0, 1]
        bc = [2, 2] if v < together_bottle_cup else [2, 3]
        mask_of_group = np.array(egg + bc + [4])
        labels[:, v] = mask_of_group[groups]
        leak = rng.random(groups.size) < 0.05
        labels[leak, v] = rng.integers(0, 5, leak.sum())
    labels[rng.random(labels.shape) < 0.1] = NOT_VISIBLE
    return labels, groups


def same(ids, a, b, groups):
    return np.bincount(ids[groups == a]).argmax() == np.bincount(ids[groups == b]).argmax()


def test_merges_over_segmentation_keeps_touching_objects_apart():
    labels, groups = scene()
    ids, info = merge_by_view_votes(labels, groups, rho=0.5)
    assert same(ids, 0, 1, groups), "egg parts are one mask in most views -> must merge"
    assert not same(ids, 2, 3, groups), "bottle and cup are separate in most views -> must stay apart"
    assert not same(ids, 0, 4, groups) and not same(ids, 2, 4, groups)
    assert info["groups_out"] == 4, info


def test_majority_decides_both_ways():
    labels, groups = scene(together_egg=3, together_bottle_cup=8)
    ids, _ = merge_by_view_votes(labels, groups, rho=0.5)
    assert not same(ids, 0, 1, groups)
    assert same(ids, 2, 3, groups)


def test_needs_enough_shared_views():
    labels, groups = scene(num_views=2, together_egg=2)
    ids, info = merge_by_view_votes(labels, groups, rho=0.5, min_views=3)
    assert info["merges"] == 0
    ids, info = merge_by_view_votes(labels, groups, rho=0.5, min_views=2)
    assert same(ids, 0, 1, groups)


def test_unassigned_stays_unassigned():
    labels, groups = scene()
    g = groups.copy()
    g[:10] = -1
    ids, _ = merge_by_view_votes(labels, g, rho=0.5)
    assert (ids[:10] == -1).all() and (ids[10:] >= 0).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
