"""CPU tests for segmentation/mask_fill.py (pixels no SAM mask covers).  Run: python tests/test_mask_fill_cpu.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segmentation.mask_fill import attach_residuals, fill_unassigned  # noqa: E402

H, W = 60, 80


def box(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def scene():
    """Two masks with a 2-pixel gap between them, and a large uncovered block on the right."""
    left, right = box(0, 60, 0, 30), box(0, 60, 32, 50)
    return [left, right]


def test_fill_covers_every_pixel_and_keeps_sam_masks():
    masks = scene()
    out, stats = fill_unassigned(masks, min_region_area=200)
    union = np.logical_or.reduce(out)
    assert union.all(), "every pixel must belong to a mask after filling"
    for before, after in zip(masks, out):
        assert (after | ~before).all(), "SAM masks only grow"
    assert stats["residual_regions"] == 1 and len(out) == 3, "the uncovered block becomes one residual mask"
    assert np.array_equal(out[2], box(0, 60, 50, 80))
    assert abs(stats["unassigned"] - (60 * 2 + 60 * 30) / (H * W)) < 1e-9


def test_small_gap_is_split_between_neighbours():
    out, _ = fill_unassigned(scene(), min_region_area=200)
    assert out[0][:, 30].all() and not out[1][:, 30].any(), "gap column next to the left mask joins the left mask"
    assert out[1][:, 31].all() and not out[0][:, 31].any(), "gap column next to the right mask joins the right mask"


def test_min_region_fraction_sets_residual_size():
    # 0.5 * H * W = 2400 > 1800 pixels of the block: it is a gap now and joins its neighbour (the 2-px gap
    # between the masks, 120 px, stays below min_region_area=200 in every test)
    out, stats = fill_unassigned(scene(), min_region_area=200, min_region_fraction=0.5)
    assert stats["residual_regions"] == 0 and len(out) == 2
    assert out[1][:, 50:].all()


def test_splitter_pieces_become_residuals():
    def halves(region, min_area):
        top = region.copy()
        top[H // 2:] = False
        return [top, region & ~top]

    out, stats = fill_unassigned(scene(), min_region_area=200, splitter=halves)
    assert stats["residual_regions"] == 2 and len(out) == 4
    assert np.array_equal(out[2] | out[3], box(0, 60, 50, 80)) and not (out[2] & out[3]).any()


def test_no_uncovered_pixels_is_a_no_op():
    full = [box(0, 60, 0, 40), box(0, 60, 40, 80)]
    out, stats = fill_unassigned(full, min_region_area=10)
    assert stats["unassigned"] == 0.0 and len(out) == 2
    assert all(np.array_equal(a, b) for a, b in zip(full, out))


class StubMerger:
    """Scores from a table {(residual_id, region_id): S}; merging takes the union."""
    merge_score_threshold = 0.8

    def __init__(self, scores):
        self.scores = scores

    def _assign_uid(self, region):
        pass

    def _compute_pair_score(self, a, b, *_):
        return self.scores.get((min(a.source_ids), min(b.source_ids)))

    def _merge_pair(self, a, b, depth_map):
        return SimpleNamespace(mask=a.mask | b.mask, area=a.area + b.area, source_ids=a.source_ids + b.source_ids)


def region(rid, area):
    return SimpleNamespace(mask=np.zeros((2, 2), bool), area=area, source_ids=[rid])


def test_residual_joins_best_larger_region_above_tau():
    regions = [region(0, 500), region(1, 400)]
    out, att = attach_residuals(StubMerger({(10, 0): 0.85, (10, 1): 0.95}), regions, [region(10, 100)], None)
    assert len(out) == 2 and att == [{"residual": 10, "target": 1, "score": 0.95, "residual_area": 100,
                                      "target_area": 400}]
    assert out[1].source_ids == [1, 10]


def test_residual_below_tau_stays_own_region():
    out, att = attach_residuals(StubMerger({(10, 0): 0.5}), [region(0, 500)], [region(10, 100)], None)
    assert len(out) == 2 and not att


def test_small_region_cannot_swallow_larger_residual():
    # the floor (residual, 900 px) scores high with a small toy (50 px): it must not join it
    out, att = attach_residuals(StubMerger({(10, 0): 0.99}), [region(0, 50)], [region(10, 900)], None)
    assert len(out) == 2 and not att


def test_residuals_never_chain_regions_together():
    # a residual touching two regions joins only one of them; the other region is unchanged
    regions = [region(0, 500), region(1, 500)]
    out, att = attach_residuals(StubMerger({(10, 0): 0.9, (10, 1): 0.9}), regions, [region(10, 100)], None)
    assert len(out) == 2 and len(att) == 1
    assert sorted(len(r.source_ids) for r in out) == [1, 2]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
