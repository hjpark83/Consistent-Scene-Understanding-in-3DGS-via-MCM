"""CPU tests for utils/view_masks.py.  Run: python tests/test_view_masks_cpu.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.view_masks import absorb_small_islands, fuse_view_ids, slic  # noqa: E402


def scene(seed=0):
    """4 objects with distinct colours; GT ids 0..3, background 4."""
    H, W = 120, 160
    gt = np.full((H, W), 4)
    gt[10:60, 10:70] = 0
    gt[10:60, 80:150] = 1
    gt[70:110, 10:70] = 2
    gt[70:110, 80:150] = 3
    colors = np.array([[220, 40, 40], [40, 200, 40], [40, 40, 220], [230, 220, 30], [120, 120, 120]])
    rng = np.random.default_rng(seed)
    rgb = np.clip(colors[gt] + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    return rgb, gt


def test_slic_respects_colour_edges():
    rgb, gt = scene()
    sp = slic(rgb, num_segments=120, compactness=10)
    # every superpixel should be (almost) pure w.r.t. the colour regions
    purities = []
    for s in np.unique(sp):
        vals = np.bincount(gt[sp == s])
        purities.append(vals.max() / vals.sum())
    assert np.mean(purities) > 0.97, np.mean(purities)


def test_fuse_merges_splits_and_fills():
    rgb, gt = scene()
    H, W = gt.shape
    local = np.full((H, W), -1)
    local[10:60, 10:40] = 0          # object 0, over-segmented into masks 0 and 1
    local[10:60, 40:70] = 1
    local[10:110, 80:150] = 2        # objects 1 and 3 under-segmented into one mask
    local[gt == 4] = 3               # background mask
    # object 2 (rows 70:110, cols 10:70) has no mask -> hole
    mask_global = np.array([0, 0, 1, 4])
    # 3D render: correct ids, blurred boundaries (shifted by 3 px) and 5% salt noise
    render = np.roll(gt, 3, axis=1).copy()
    rng = np.random.default_rng(1)
    noise = rng.random((H, W)) < 0.05
    render[noise] = rng.integers(0, 5, noise.sum())

    plain, _ = fuse_view_ids(local, mask_global, render, superpixels=None)
    fused, stats = fuse_view_ids(local, mask_global, render, superpixels=slic(rgb, 150, 10))
    acc_plain = (plain == gt).mean()
    acc = (fused == gt).mean()
    assert stats["split_masks"] == 1, stats
    assert stats["filled_px"] > 0.8 * (gt == 2).sum(), stats
    assert acc > 0.97 and acc > acc_plain + 0.2, (acc, acc_plain)
    # merged over-segmentation keeps a single id and the exact mask boundary
    assert (fused[10:60, 10:70] == 0).all()

    # complete=True: no unknown pixel left, even where the render is empty, and accuracy holds
    sparse = render.copy()
    sparse[:, :20] = -1   # render empty on the left strip (e.g. no Gaussians there)
    local2 = local.copy()
    local2[:, :20] = -1   # ... and no MCM mask either
    done, st = fuse_view_ids(local2, mask_global, sparse, superpixels=slic(rgb, 150, 10), complete=True)
    assert (done >= 0).all() and st["completed_px"] > 0
    assert (done == gt).mean() > 0.95, (done == gt).mean()


def test_absorb_small_islands():
    m = np.zeros((50, 50), int)
    m[:, 25:] = 1
    m[10:12, 5:7] = 2      # 4-px island inside 0
    m[30, 40] = 0          # 1-px island inside 1
    m[0:3, 0:3] = -1       # unknown corner speck (9 px)
    o = absorb_small_islands(m, 10)
    assert (o[10:12, 5:7] == 0).all() and o[30, 40] == 1 and (o[0:3, 0:3] == 0).all()
    assert (o[:, 25:] == 1).all() and (o[:, :25] == 0).all()
    big = absorb_small_islands(m, 3)  # islands >= 3 px survive
    assert (big[10:12, 5:7] == 2).all() and big[30, 40] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
