"""Fill pixels that no SAM mask covers, before Multi-Cue Mask Merging.

MCM only merges the masks SAM produced, so pixels outside every mask (gaps between neighbouring masks and
regions SAM dropped altogether, often walls, floors and background, sometimes whole objects) would stay
unassigned. They come in two kinds:

* small gaps (thin slivers between masks): each pixel joins the nearest mask, which splits a sliver
  between the masks on either side along its middle;
* large uncovered regions: these can span several things (a basket and the toy in front of it, both missed by
  SAM's automatic generator). With a SAM predictor they are split by point prompts placed at the most interior
  uncovered pixel; every piece becomes an extra ("residual") initial mask, and MCM's semantic / depth / edge
  score decides whether it belongs to a neighbour or stays an object of its own (attach_residuals).
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


def _crop(mask: np.ndarray, pad: int = 0):
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + 1 + pad)
    return slice(y0, y1), slice(x0, x1)


def sam_point_splitter(predictor, image: np.ndarray, max_prompts: int = 8,
                       long_edge: int = 1024) -> Callable[[np.ndarray, int], List[np.ndarray]]:
    """split(region, min_area) -> disjoint pieces of `region` following SAM's boundaries.

    Repeatedly prompts SAM (segment_anything.SamPredictor) with one positive point at the most interior pixel of
    the still unsplit part and cuts off what the best-scoring mask covers there. The image embedding is computed
    once per image, on the first call."""
    state = {}

    def embed():
        h, w = image.shape[:2]
        scale = min(1.0, long_edge / max(h, w))
        small = image if scale == 1.0 else np.asarray(
            Image.fromarray(image).resize((round(w * scale), round(h * scale)), Image.BILINEAR))
        predictor.set_image(small)
        state.update(scale=scale, size=(w, h))

    def split(region: np.ndarray, min_area: int) -> List[np.ndarray]:
        if not state:
            embed()
        remaining, pieces = region.copy(), []
        for _ in range(max_prompts):
            if remaining.sum() < min_area:
                break
            sy, sx = _crop(remaining, 1)
            dist = ndimage.distance_transform_edt(np.pad(remaining[sy, sx], 1))[1:-1, 1:-1]
            y, x = np.unravel_index(np.argmax(dist), dist.shape)
            y, x = y + sy.start, x + sx.start
            masks, scores, _ = predictor.predict(point_coords=np.array([[x * state["scale"], y * state["scale"]]]),
                                                 point_labels=np.array([1]), multimask_output=True)
            m = np.asarray(Image.fromarray(masks[int(np.argmax(scores))]).resize(state["size"], Image.NEAREST))
            # keep the part connected to the prompt and other large parts; SAM masks on dark or textured
            # surfaces have ragged edges whose crumbs would become speckles (they join the nearest mask instead)
            lab, _ = ndimage.label(m & remaining)
            sizes = np.bincount(lab.ravel())
            keep = (sizes >= min_area)
            keep[0] = False
            keep[lab[y, x]] = lab[y, x] > 0
            piece = keep[lab]
            if not piece[y, x] or piece.sum() < min_area:
                break
            pieces.append(piece)
            remaining &= ~piece
        lab, n = ndimage.label(remaining)       # what SAM did not claim: large leftovers stay as pieces
        for k, size in enumerate(np.bincount(lab.ravel(), minlength=n + 1)[1:], start=1):
            if size >= min_area or not pieces:
                pieces.append(lab == k)
        return pieces

    return split


def fill_unassigned(masks: Sequence[np.ndarray], min_region_area: int, min_region_fraction: float = 0.001,
                    splitter: Optional[Callable[[np.ndarray, int], List[np.ndarray]]] = None
                    ) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Return (masks covering every pixel, stats). Input masks are only extended into gaps; residual masks are
    appended after them, so the indices of the SAM masks are unchanged.

    Uncovered connected regions of at least max(min_region_area, min_region_fraction * H * W) pixels become
    residual masks (split by `splitter` when given); the remaining uncovered pixels join the nearest mask."""
    masks = [np.asarray(m, bool) for m in masks]
    stats = {"unassigned": 0.0, "gap_filled": 0.0, "residual_regions": 0, "residual_area": 0.0}
    if not masks:
        return masks, stats
    h, w = masks[0].shape
    owner = np.full((h, w), -1, np.int32)           # largest mask first, smaller masks on top (as build_label_map)
    for i in np.argsort([-m.sum() for m in masks], kind="stable"):
        owner[masks[i]] = i
    uncovered = owner < 0
    stats["unassigned"] = float(uncovered.mean())
    if not uncovered.any():
        return masks, stats

    min_area = max(int(min_region_area), int(min_region_fraction * h * w))
    comp, n = ndimage.label(uncovered)
    sizes = np.bincount(comp.ravel(), minlength=n + 1)
    residuals = []
    for c in np.flatnonzero(sizes >= min_area):
        if c == 0:
            continue
        region = comp == c
        residuals += splitter(region, min_area) if splitter is not None else [region]
    for k, r in enumerate(residuals):
        owner[r] = len(masks) + k
    gaps = owner < 0

    out = [m.copy() for m in masks] + residuals
    if gaps.any() and not gaps.all():
        # A gap pixel joins the mask owning the nearest assigned pixel. The distance transform runs on the
        # bounding box of each group of nearby gaps only (gaps are small, images can be 12 MP).
        groups, _ = ndimage.label(ndimage.binary_dilation(gaps, iterations=2))
        for sl in ndimage.find_objects(groups):
            pad = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) // 2 + 2
            y0, y1 = max(0, sl[0].start - pad), min(h, sl[0].stop + pad)
            x0, x1 = max(0, sl[1].start - pad), min(w, sl[1].stop + pad)
            unc, own = gaps[y0:y1, x0:x1], owner[y0:y1, x0:x1]
            if unc.all():
                continue
            _, (iy, ix) = ndimage.distance_transform_edt(unc, return_indices=True)
            nearest = own[iy, ix]
            gy, gx = np.nonzero(unc)
            for i in np.unique(nearest[gy, gx]):
                sel = nearest[gy, gx] == i
                out[i][gy[sel] + y0, gx[sel] + x0] = True
    stats.update(gap_filled=float(gaps.mean()), residual_regions=len(residuals),
                 residual_area=float(sum(r.sum() for r in residuals) / (h * w)))
    return out, stats


def attach_residuals(merger, regions: list, residuals: list, edge_map: np.ndarray, depth_map=None,
                     depth_gradients=None) -> Tuple[list, List[Dict[str, object]]]:
    """Second MCM phase for residual regions, run after the SAM masks have been merged.

    Each residual region (largest first) joins the one adjacent region with the highest composite score
    S(i, j) if that score passes tau and the region is at least as large as the residual (the residual fills
    a part SAM missed of a bigger region); otherwise it stays a region of its own. Residuals never merge two
    existing regions with each other, so a large uncovered area touching many objects cannot chain them
    together, and a small object cannot swallow a large uncovered floor or wall. Returns (regions, attachments) with attachments = [{"residual", "target", "score"}] using the
    regions' first source ids."""
    out = list(regions)
    attachments = []
    for res in sorted(residuals, key=lambda r: -r.area):
        merger._assign_uid(res)
        best, best_score = None, float("-inf")
        for k, region in enumerate(out):
            if region.area < res.area:
                continue
            score = merger._compute_pair_score(res, region, edge_map, depth_map, depth_gradients)
            if score is not None and score > best_score:
                best, best_score = k, score
        if best is None or best_score <= merger.merge_score_threshold:
            out.append(res)
            continue
        target = out[best]
        merged = merger._merge_pair(target, res, depth_map)
        merger._assign_uid(merged)
        out[best] = merged
        attachments.append({"residual": int(min(res.source_ids)), "target": int(min(target.source_ids)),
                            "score": round(float(best_score), 4), "residual_area": int(res.area),
                            "target_area": int(target.area)})
    return out, attachments
