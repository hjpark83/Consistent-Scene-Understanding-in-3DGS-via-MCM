"""
Cross-view consistent, object-wise 2D ID maps from per-view MCM masks + 3D IDs.

Boundaries come from the image (MCM/SAM masks, refined by SLIC superpixels);
identities come from the 3D consensus IDs. Per view:
  * an MCM mask whose 3D support is one object takes that object's ID as a whole
    (over-segmented pieces of one object merge, and keep their crisp SAM boundary);
  * an MCM mask that covers several 3D objects (2D under-segmentation) is split
    along superpixel boundaries by the rendered 3D IDs;
  * pixels outside every MCM mask are filled from the rendered 3D IDs, again per
    superpixel so the fill follows image edges.
"""
from typing import Optional

import numpy as np
import torch


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def slic(rgb: np.ndarray, num_segments: int = 1500, compactness: float = 10.0, iterations: int = 8) -> np.ndarray:
    """
    Plain SLIC (Achanta et al.) on a uint8 RGB image. Each pixel compares itself
    with the 3x3 grid neighbourhood of seed cells, so it is fully vectorised.
    Returns (H, W) int64 superpixel labels (grid-cell index; may be non-contiguous).
    """
    H, W = rgb.shape[:2]
    lab = torch.from_numpy(rgb_to_lab(rgb))  # (H, W, 3), L/a/b in 0..255 (OpenCV 8-bit scaling)
    S = max(2, int(round(np.sqrt(H * W / max(num_segments, 1)))))
    gh, gw = max(1, H // S), max(1, W // S)
    ys = torch.arange(H, dtype=torch.float32)
    xs = torch.arange(W, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    feats = torch.cat([lab, yy[..., None], xx[..., None]], dim=-1).reshape(-1, 5)  # (P, 5)

    cy = ((torch.arange(gh, dtype=torch.float32) + 0.5) * H / gh)
    cx = ((torch.arange(gw, dtype=torch.float32) + 0.5) * W / gw)
    gy, gx = torch.meshgrid(cy, cx, indexing="ij")
    centers = torch.zeros(gh * gw, 5)
    centers[:, 3], centers[:, 4] = gy.reshape(-1), gx.reshape(-1)
    iy = gy.reshape(-1).long().clamp(0, H - 1)
    ix = gx.reshape(-1).long().clamp(0, W - 1)
    centers[:, :3] = lab[iy, ix]

    cell_y = (yy * gh / H).long().clamp(0, gh - 1).reshape(-1)
    cell_x = (xx * gw / W).long().clamp(0, gw - 1).reshape(-1)
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    cand = []
    for dy, dx in offsets:
        ny, nx = cell_y + dy, cell_x + dx
        ok = (ny >= 0) & (ny < gh) & (nx >= 0) & (nx < gw)
        cand.append(torch.where(ok, ny * gw + nx, torch.full_like(ny, -1)))
    cand = torch.stack(cand, 1)  # (P, 9)
    spatial_w = (compactness / S) ** 2

    labels = None
    for _ in range(iterations):
        c = centers[cand.clamp(min=0)]  # (P, 9, 5)
        d_col = ((feats[:, None, :3] - c[..., :3]) ** 2).sum(-1)
        d_xy = ((feats[:, None, 3:] - c[..., 3:]) ** 2).sum(-1)
        dist = d_col + spatial_w * d_xy
        dist[cand < 0] = float("inf")
        labels = cand.gather(1, dist.argmin(1, keepdim=True)).squeeze(1)
        sums = torch.zeros_like(centers).index_add_(0, labels, feats)
        counts = torch.bincount(labels, minlength=centers.shape[0]).float()
        nonempty = counts > 0
        centers[nonempty] = sums[nonempty] / counts[nonempty, None]
    return labels.reshape(H, W).numpy().astype(np.int64)


def _region_majority(region: np.ndarray, values: np.ndarray, num_regions: int, min_coverage: float):
    """Per region: most frequent value >= 0 and its coverage (fraction of the region's pixels)."""
    ok = values >= 0
    size = np.bincount(region.ravel(), minlength=num_regions)
    out = np.full(num_regions, -1, dtype=np.int64)
    if not ok.any():
        return out
    vmax = int(values.max()) + 1
    key = region[ok].astype(np.int64) * vmax + values[ok]
    uniq, cnt = np.unique(key, return_counts=True)
    r, v = uniq // vmax, uniq % vmax
    order = np.lexsort((-cnt, r))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = r[order][1:] != r[order][:-1]
    rr, vv, cc = r[order][first], v[order][first], cnt[order][first]
    good = cc >= min_coverage * np.maximum(size[rr], 1)
    out[rr[good]] = vv[good]
    return out


def fuse_view_ids(
    local_masks: np.ndarray,
    mask_global: np.ndarray,
    render_ids: np.ndarray,
    superpixels: Optional[np.ndarray] = None,
    split_min_share: float = 0.25,
    split_min_pixels: int = 400,
    fill_min_coverage: float = 0.5,
    fill_holes: bool = True,
    complete: bool = False,
):
    """
    local_masks : (H, W) int, MCM local mask index, -1 = no mask
    mask_global : (M,) int, majority 3D ID of each local mask (-1 = none)
    render_ids  : (H, W) int, 3D IDs rendered into this view (-1 = empty)
    superpixels : (H, W) int or None (None = no splitting/filling refinement beyond masks)
    complete    : give every remaining unknown pixel the nearest known ID, snapped per
                  region (superpixel x mask) to the region's majority -> no unknown pixels

    Returns (H, W) int64 global ID map (-1 = unknown) and a stats dict.
    """
    H, W = local_masks.shape
    M = int(mask_global.shape[0])
    out = np.full((H, W), -1, dtype=np.int64)
    inside = local_masks >= 0
    out[inside] = mask_global[local_masks[inside]]

    stats = {"masks": M, "split_masks": 0, "filled_px": 0, "completed_px": 0}
    if superpixels is None:
        return (_complete_nearest(out, None, stats) if complete else out), stats

    # Regions = superpixel x (mask or hole): refinement never crosses a SAM boundary.
    mask_key = np.where(inside, local_masks, M)  # M = hole
    _, region = np.unique(superpixels.astype(np.int64) * (M + 1) + mask_key, return_inverse=True)
    region = region.reshape(H, W)
    num_regions = int(region.max()) + 1
    region_render = _region_majority(region, render_ids, num_regions, min_coverage=0.0)
    region_mask = np.full(num_regions, M, dtype=np.int64)
    region_mask[region.ravel()] = mask_key.ravel()

    # Under-segmented masks: a second 3D object holds a large share of the mask's rendered pixels.
    if M > 0:
        rv = render_ids >= 0
        key = local_masks[inside & rv].astype(np.int64) * (int(render_ids.max()) + 1) + render_ids[inside & rv]
        if key.size:
            vmax = int(render_ids.max()) + 1
            uniq, cnt = np.unique(key, return_counts=True)
            m_of, g_of = uniq // vmax, uniq % vmax
            mask_px = np.bincount(local_masks[inside & rv], minlength=M)
            order = np.argsort(region_mask, kind="stable")
            bounds = np.searchsorted(region_mask[order], np.arange(M + 2))
            new = np.full(num_regions, -1, dtype=np.int64)
            for m in np.unique(m_of):
                sel = m_of == m
                g, c = g_of[sel], cnt[sel]
                other = (g != mask_global[m]) & (c >= split_min_pixels) & (c >= split_min_share * mask_px[m])
                if not other.any():
                    continue
                stats["split_masks"] += 1
                allowed = g[(c >= split_min_pixels) | (g == mask_global[m])]
                rs = order[bounds[m]:bounds[m + 1]]
                ok = np.isin(region_render[rs], allowed)
                new[rs[ok]] = region_render[rs[ok]]
            relabel = new[region]
            out = np.where(relabel >= 0, relabel, out)

    if fill_holes:
        hole_render = _region_majority(region, render_ids, num_regions, min_coverage=fill_min_coverage)
        hole_regions = np.nonzero((region_mask == M) & (hole_render >= 0))[0]
        if hole_regions.size:
            lut = np.full(num_regions, -1, dtype=np.int64)
            lut[hole_regions] = hole_render[hole_regions]
            fill = lut[region]
            sel = (~inside) & (fill >= 0)
            out[sel] = fill[sel]
            stats["filled_px"] = int(sel.sum())
    if complete:
        out = _complete_nearest(out, region, stats)
    return out, stats


def _complete_nearest(out: np.ndarray, region: Optional[np.ndarray], stats: dict) -> np.ndarray:
    """Unknown pixels take the nearest known ID; with `region`, each region's unknown pixels
    take the majority of those nearest IDs so the completion follows image edges."""
    from scipy import ndimage

    unknown = out < 0
    if not unknown.any() or unknown.all():
        return out
    _, (iy, ix) = ndimage.distance_transform_edt(unknown, return_indices=True)
    nearest = out[iy, ix]
    filled = nearest
    if region is not None:
        num_regions = int(region.max()) + 1
        major = _region_majority(region, np.where(unknown, nearest, -1), num_regions, min_coverage=0.0)
        snapped = major[region]
        filled = np.where(snapped >= 0, snapped, nearest)
    stats["completed_px"] = int(unknown.sum())
    return np.where(unknown, filled, out)


def absorb_small_islands(id_map: np.ndarray, min_pixels: int, max_rounds: int = 3) -> np.ndarray:
    """
    Connected components (4-connectivity) of one ID smaller than `min_pixels` take the
    most common ID on their 1-pixel border (unknown -1 counts as an ID too, so speckle
    inside unknown areas becomes unknown). Removes salt noise from the 3D-ID fill.
    """
    from scipy import ndimage

    out = id_map.copy()
    H, W = out.shape
    for _ in range(max_rounds):
        changed = False
        for gid in np.unique(out):
            comp, n = ndimage.label(out == gid)
            if n == 0:
                continue
            sizes = np.bincount(comp.ravel())
            small = np.nonzero(sizes < min_pixels)[0]
            small = small[small > 0]
            if small.size == 0:
                continue
            slices = ndimage.find_objects(comp)
            for c in small:
                sl = slices[c - 1]
                y0, y1 = max(sl[0].start - 1, 0), min(sl[0].stop + 1, H)
                x0, x1 = max(sl[1].start - 1, 0), min(sl[1].stop + 1, W)
                inside = comp[y0:y1, x0:x1] == c
                border = ndimage.binary_dilation(inside) & ~inside
                vals = out[y0:y1, x0:x1][border]
                vals = vals[vals != gid]
                if vals.size == 0:
                    continue
                uniq, cnt = np.unique(vals, return_counts=True)
                out[y0:y1, x0:x1][inside] = uniq[np.argmax(cnt)]
                changed = True
        if not changed:
            break
    return out
