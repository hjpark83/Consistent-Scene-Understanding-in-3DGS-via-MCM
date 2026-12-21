"""
3D consensus grouping of Gaussians from per-view 2D masks.

Instead of matching 2D masks across views (which either fragments objects
into short tracks or chains unrelated masks through semantic similarity),
identities are decided in 3D:

  1. label matrix   L[g, v] = local mask id of Gaussian g in view v
                     (-2 not visible, -1 visible but outside every mask);
  2. kNN graph       Gaussians connected to their k nearest 3D neighbours;
  3. edge weight     fraction of *co-visible, co-labelled* views in which the
                     two Gaussians fall into the same 2D mask;
  4. components      edges with weight >= tau and enough shared views are kept;
                     connected components are the 3D objects;
  5. cleanup         tiny components are absorbed by their neighbours' IDs;
  6. 2D mapping      every 2D mask takes the majority 3D ID of its Gaussians,
                     giving a cross-view consistent (view, mask) -> ID map.

A mask split in a minority of views does not split the object (the majority
of views still co-label the Gaussians), and nothing depends on view order.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from utils.feature_lifting import (
    apply_zbuffer_visibility,
    build_projection_depth_buffer,
    ndc_to_pixel_indices,
    project_points_to_camera,
)

NOT_VISIBLE = -2
NO_MASK = -1


@torch.no_grad()
def occluder_radii(scales_log: np.ndarray, opacity: np.ndarray, sigma: float = 1.5,
                   min_opacity: float = 0.3) -> np.ndarray:
    """World-space occluder radius per Gaussian: sigma x its middle scale (a disk's in-plane
    extent without the long axis of needles); 0 for Gaussians too transparent to occlude."""
    s = np.sort(np.exp(np.asarray(scales_log, dtype=np.float64)), axis=1)
    r = sigma * s[:, 1]
    return np.where(np.asarray(opacity) >= min_opacity, r, 0.0).astype(np.float32)


def build_splat_depth_buffer(
    xyz: torch.Tensor,
    radius: torch.Tensor,
    camera,
    width: int,
    height: int,
    max_radius: int = 8,
    batch_size: int = 500_000,
) -> torch.Tensor:
    """
    Depth buffer in which every occluder covers its projected footprint (a square of
    r = f * radius / depth pixels, rounded down to a power of two, capped at max_radius),
    not only its center pixel. A center-only buffer has holes between centers through
    which Gaussians behind a surface look visible and pick up that surface's mask label.
    Implemented as one center buffer per radius bucket + min-pooling (CPU friendly).
    """
    fx = width / (2.0 * math.tan(camera.FoVx * 0.5))
    buckets = [0] + [2 ** i for i in range(int(math.log2(max(max_radius, 1))) + 1)]
    buffers = {r: torch.full((height * width,), float("inf"), device=xyz.device) for r in buckets}
    for start in range(0, int(xyz.shape[0]), batch_size):
        stop = min(start + batch_size, int(xyz.shape[0]))
        ndc, depth, valid = project_points_to_camera(xyz[start:stop], camera)
        rad = radius[start:stop].to(xyz.device)
        valid = valid & (rad > 0)
        if not valid.any():
            continue
        xi, yi = ndc_to_pixel_indices(ndc, width, height)
        r_px = (fx * rad / depth.clamp(min=1e-6)).clamp(max=float(max_radius))
        bucket = torch.where(r_px < 1.0, torch.zeros_like(r_px), torch.exp2(torch.floor(torch.log2(r_px.clamp(min=1.0)))))
        flat = (yi * width + xi).long()
        for r in buckets:
            sel = valid & (bucket == r)
            if sel.any():
                buffers[r].scatter_reduce_(0, flat[sel], depth[sel].float(), reduce="amin", include_self=True)
    out = buffers[0].view(height, width)
    for r in buckets[1:]:
        b = buffers[r].view(1, 1, height, width)
        if torch.isinf(b).all():
            continue
        pooled = -torch.nn.functional.max_pool2d(-b, kernel_size=2 * r + 1, stride=1, padding=r)
        out = torch.minimum(out, pooled[0, 0])
    return out


def compute_view_labels(
    xyz: torch.Tensor,
    view_entries: Sequence[Tuple[object, object]],
    zbuffer_abs_tolerance: float = 0.02,
    zbuffer_rel_tolerance: float = 0.03,
    batch_size: int = 500_000,
    occluder_radius: Optional[np.ndarray] = None,
    max_occluder_px: int = 8,
) -> np.ndarray:
    """
    Label matrix (N, V) int16 for view_entries = [(camera, FeatureFieldViewData), ...].

    Visibility uses center projection + a z-buffer (CPU friendly). With occluder_radius
    (world radius per Gaussian, see occluder_radii) the z-buffer splats each occluder over
    its footprint; without it only centers are written (leaky: holes between centers).
    Swap for rasterizer contribution weights when a GPU is available.
    """
    n_points = int(xyz.shape[0])
    labels = np.full((n_points, len(view_entries)), NOT_VISIBLE, dtype=np.int16)
    radius = None if occluder_radius is None else torch.as_tensor(occluder_radius, dtype=torch.float32)
    for v, (camera, view) in enumerate(view_entries):
        mask_indices = view.mask_indices.long().to(xyz.device)
        if radius is None:
            depth_buffer = build_projection_depth_buffer(xyz, camera, view.width, view.height, batch_size=batch_size)
        else:
            depth_buffer = build_splat_depth_buffer(xyz, radius, camera, view.width, view.height,
                                                    max_radius=max_occluder_px, batch_size=batch_size)
        for start in range(0, n_points, batch_size):
            stop = min(start + batch_size, n_points)
            ndc, depth, valid = project_points_to_camera(xyz[start:stop], camera)
            valid = apply_zbuffer_visibility(
                ndc, depth, valid, depth_buffer, view.width, view.height,
                abs_tolerance=zbuffer_abs_tolerance, rel_tolerance=zbuffer_rel_tolerance,
            )
            xi, yi = ndc_to_pixel_indices(ndc, view.width, view.height)
            local = mask_indices[yi, xi]
            column = torch.where(valid, local, torch.full_like(local, NOT_VISIBLE))
            labels[start:stop, v] = column.cpu().numpy().astype(np.int16)
    return labels


def relabel_compact(labels: np.ndarray) -> np.ndarray:
    """Map IDs to 0..K-1 ordered by decreasing size; -1 stays -1."""
    out = np.full_like(labels, -1)
    valid = labels >= 0
    if not valid.any():
        return out
    ids, counts = np.unique(labels[valid], return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    lut = np.full(labels.max() + 1, -1, dtype=np.int64)
    lut[order] = np.arange(order.shape[0])
    out[valid] = lut[labels[valid]]
    return out


def masks_to_global(labels: np.ndarray, gaussian_ids: np.ndarray, min_votes: int = 1, opacity=None):
    """(view, local mask) -> majority 3D ID of the Gaussians it contains."""
    mapping: Dict[Tuple[int, int], int] = {}
    weights = np.ones(labels.shape[0]) if opacity is None else np.asarray(opacity, dtype=np.float64)
    for v in range(labels.shape[1]):
        col = labels[:, v]
        sel = (col >= 0) & (gaussian_ids >= 0)
        if not sel.any():
            continue
        local, gid, w = col[sel].astype(np.int64), gaussian_ids[sel], weights[sel]
        key = local * (gaussian_ids.max() + 1) + gid
        uniq, inv = np.unique(key, return_inverse=True)
        score = np.bincount(inv, weights=w)
        count = np.bincount(inv)
        m, g = uniq // (gaussian_ids.max() + 1), uniq % (gaussian_ids.max() + 1)
        order = np.lexsort((-score, m))
        first = np.ones(order.shape[0], dtype=bool)
        first[1:] = m[order][1:] != m[order][:-1]
        for idx in order[first]:
            if count[idx] >= min_votes:
                mapping[(v, int(m[idx]))] = int(g[idx])
    return mapping


# ---------------------------------------------------------------------------
# Mask-level variant: average-linkage clustering of 2D masks with 3D-backed
# affinities, then per-Gaussian majority vote. Robust to single bridges.
# ---------------------------------------------------------------------------
def mask_affinity_matrix(
    labels: np.ndarray,
    weights: Optional[np.ndarray] = None,
    min_covisible: int = 20,
    max_points: int = 300_000,
    seed: int = 0,
):
    """
    Dense (M, M) affinity and evidence matrices over all 2D masks.

    affinity[a, b] = min(cov(a->b), cov(b->a)) for masks in different views, where
      cov(a->b) = |G(a) ∩ G(b)| / |G(a) ∩ visible(view(b))| (weighted counts);
    pairs with fewer than `min_covisible` co-visible Gaussians carry no evidence.
    Different masks of the same view get affinity 0 (the view separated them).
    Returns (affinity, known, mask_keys) with mask_keys[i] = (view, local_id).
    """
    n_points, n_views = labels.shape
    rng = np.random.default_rng(seed)
    labelled = (labels >= 0).any(axis=1)
    candidates = np.where(labelled)[0]
    if candidates.shape[0] > max_points:
        p = None if weights is None else weights[candidates] / weights[candidates].sum()
        candidates = np.sort(rng.choice(candidates, size=max_points, replace=False, p=p))
    L = labels[candidates].astype(np.int64)
    w = np.ones(candidates.shape[0]) if weights is None else np.asarray(weights)[candidates].astype(np.float64)

    mask_keys: List[Tuple[int, int]] = []
    offsets = np.zeros(n_views + 1, dtype=np.int64)
    for v in range(n_views):
        n_local = int(labels[:, v].max()) + 1 if (labels[:, v] >= 0).any() else 0
        offsets[v + 1] = offsets[v] + n_local
        mask_keys.extend((v, m) for m in range(n_local))
    n_masks = int(offsets[-1])
    affinity = np.zeros((n_masks, n_masks), dtype=np.float32)
    known = np.zeros((n_masks, n_masks), dtype=bool)

    for v in range(n_views):
        lo, hi = offsets[v], offsets[v + 1]
        known[lo:hi, lo:hi] = True  # same view: distinct masks => affinity 0
    np.fill_diagonal(known, False)

    for i in range(n_views):
        li = L[:, i]
        in_i = li >= 0
        if not in_i.any():
            continue
        vis_i = li != NOT_VISIBLE
        for j in range(i + 1, n_views):
            lj = L[:, j]
            vis_j = lj != NOT_VISIBLE
            ni, nj = offsets[i + 1] - offsets[i], offsets[j + 1] - offsets[j]
            if ni == 0 or nj == 0:
                continue
            # |G(a) ∩ visible(j)| for masks a of view i, and vice versa.
            sel_a = in_i & vis_j
            sel_b = (lj >= 0) & vis_i
            if sel_a.sum() < min_covisible or sel_b.sum() < min_covisible:
                continue
            denom_a = np.bincount(li[sel_a], weights=w[sel_a], minlength=ni)
            denom_b = np.bincount(lj[sel_b], weights=w[sel_b], minlength=nj)
            both = in_i & (lj >= 0)
            joint = np.bincount(li[both] * nj + lj[both], weights=w[both], minlength=ni * nj).reshape(ni, nj)
            cov_ab = joint / np.maximum(denom_a[:, None], 1e-9)
            cov_ba = joint / np.maximum(denom_b[None, :], 1e-9)
            count_a = np.bincount(li[sel_a], minlength=ni)
            count_b = np.bincount(lj[sel_b], minlength=nj)
            enough = (count_a[:, None] >= min_covisible) & (count_b[None, :] >= min_covisible)
            block = np.where(enough, np.minimum(cov_ab, cov_ba), 0.0).astype(np.float32)
            ri, rj = slice(offsets[i], offsets[i + 1]), slice(offsets[j], offsets[j + 1])
            affinity[ri, rj] = block
            affinity[rj, ri] = block.T
            known[ri, rj] = enough
            known[rj, ri] = enough.T
    return affinity, known, mask_keys


def average_linkage(affinity: np.ndarray, known: np.ndarray, threshold: float, min_evidence: int = 1):
    """
    Greedy average-linkage agglomeration where unknown pairs are ignored.
    Clusters merge while the mean known affinity between them is >= threshold.
    Returns cluster labels (M,).
    """
    n = affinity.shape[0]
    S = np.where(known, affinity, 0.0).astype(np.float64)
    C = known.astype(np.float64)
    active = np.ones(n, dtype=bool)
    labels = np.arange(n)

    def row_best(r):
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = np.where((C[r] >= min_evidence) & active, S[r] / np.maximum(C[r], 1e-12), -np.inf)
        avg[r] = -np.inf
        b = int(np.argmax(avg))
        return avg[b], b

    best_val = np.full(n, -np.inf)
    best_idx = np.zeros(n, dtype=np.int64)
    for r in range(n):
        best_val[r], best_idx[r] = row_best(r)

    while True:
        cand = np.where(active, best_val, -np.inf)
        a = int(np.argmax(cand))
        if cand[a] < threshold:
            break
        b = int(best_idx[a])
        if not active[b]:
            best_val[a], best_idx[a] = row_best(a)
            continue
        # merge b into a
        S[a] += S[b]; S[:, a] += S[:, b]
        C[a] += C[b]; C[:, a] += C[:, b]
        S[a, a] = C[a, a] = 0.0
        active[b] = False
        S[b] = 0.0; S[:, b] = 0.0; C[b] = 0.0; C[:, b] = 0.0
        labels[labels == b] = a
        best_val[b] = -np.inf
        best_val[a], best_idx[a] = row_best(a)
        # rows whose best partner was a or b (or that may now prefer a) need refresh
        stale = active & ((best_idx == a) | (best_idx == b))
        with np.errstate(invalid="ignore", divide="ignore"):
            to_a = np.where(C[:, a] >= min_evidence, S[:, a] / np.maximum(C[:, a], 1e-12), -np.inf)
        improve = active & (to_a > best_val)
        improve[a] = False
        best_val[improve], best_idx[improve] = to_a[improve], a
        for r in np.where(stale & ~improve)[0]:
            if r != a:
                best_val[r], best_idx[r] = row_best(r)
    return labels


def mask_consensus_grouping(
    labels: np.ndarray,
    threshold: float = 0.5,
    weights: Optional[np.ndarray] = None,
    min_covisible: int = 20,
    max_points: int = 300_000,
    min_votes: int = 2,
):
    """
    Mask-level clustering + per-Gaussian majority vote.
    Returns (gaussian_ids (N,), info, mask_cluster dict (view, local) -> cluster).
    """
    affinity, known, mask_keys = mask_affinity_matrix(labels, weights, min_covisible, max_points)
    clusters = average_linkage(affinity, known, threshold)
    mask_cluster = {key: int(c) for key, c in zip(mask_keys, clusters)}

    n_points, n_views = labels.shape
    offsets = np.zeros(n_views + 1, dtype=np.int64)
    for v in range(n_views):
        offsets[v + 1] = offsets[v] + ((int(labels[:, v].max()) + 1) if (labels[:, v] >= 0).any() else 0)
    flat_cluster = clusters.astype(np.int64)

    # Per-Gaussian majority over views of the cluster of the mask it falls into.
    num_clusters = int(flat_cluster.max()) + 1
    votes_key = []
    for v in range(n_views):
        col = labels[:, v].astype(np.int64)
        sel = col >= 0
        g = np.where(sel)[0]
        votes_key.append(g * num_clusters + flat_cluster[offsets[v] + col[sel]])
    keys = np.concatenate(votes_key) if votes_key else np.zeros(0, dtype=np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    pts, cl = uniq // num_clusters, uniq % num_clusters
    order = np.lexsort((-counts, pts))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = pts[order][1:] != pts[order][:-1]
    ids = np.full(n_points, -1, dtype=np.int64)
    win = order[first]
    ok = counts[win] >= min_votes
    ids[pts[win][ok]] = cl[win][ok]
    ids = relabel_compact(ids)
    info = {"masks": len(mask_keys), "mask_clusters": int(len(np.unique(clusters))),
            "known_pairs": int(known.sum() // 2), "final_ids": int(ids.max() + 1)}
    return ids, info, mask_cluster


def _view_mask_histograms(labels: np.ndarray, gaussian_ids: np.ndarray, weights: np.ndarray, num_ids: int,
                          min_points: int):
    """Per view: (K, M_v) weighted histogram of each 3D group's Gaussians over the view's masks,
    and a (K,) flag for groups with >= min_points labelled Gaussians in that view."""
    hists, valid = [], []
    assigned = gaussian_ids >= 0
    for v in range(labels.shape[1]):
        col = labels[:, v].astype(np.int64)
        sel = assigned & (col >= 0)
        n_masks = int(col.max()) + 1 if (col >= 0).any() else 0
        if n_masks == 0 or not sel.any():
            hists.append(np.zeros((num_ids, 1)))
            valid.append(np.zeros(num_ids, dtype=bool))
            continue
        key = gaussian_ids[sel] * n_masks + col[sel]
        h = np.bincount(key, weights=weights[sel], minlength=num_ids * n_masks).reshape(num_ids, n_masks)
        n = np.bincount(gaussian_ids[sel], minlength=num_ids)
        hists.append(h)
        valid.append(n >= min_points)
    return hists, valid


def _together_rows(hists, valid, rows: np.ndarray):
    """For groups `rows` vs all groups: summed per-view histogram intersection and number of
    views where both are segmented. Intersection of normalised mask distributions is 1 when the
    view puts both groups in the same mask(s) and 0 when it puts them in different masks."""
    num_ids = hists[0].shape[0]
    score = np.zeros((rows.shape[0], num_ids))
    views = np.zeros((rows.shape[0], num_ids))
    for h, ok in zip(hists, valid):
        if not ok[rows].any():
            continue
        p = h / np.maximum(h.sum(1, keepdims=True), 1e-12)
        pr = p[rows]
        inter = np.minimum(pr[:, None, :], p[None, :, :]).sum(-1)
        both = ok[rows][:, None] & ok[None, :]
        score += np.where(both, inter, 0.0)
        views += both
    return score, views


def merge_by_view_votes(
    labels: np.ndarray,
    gaussian_ids: np.ndarray,
    weights: Optional[np.ndarray] = None,
    rho: float = 0.5,
    min_views: int = 3,
    min_points: int = 20,
):
    """
    Agglomerate 3D groups that most views segment as one object.

    Mask-level linkage cannot tell 2D over-segmentation (an object split into parts in some
    views) from 2D under-segmentation (two touching objects in one mask in some views): both
    look like part -> whole containment. What separates them is how many views agree. Here,
    for groups a, b and every view that segments both (>= min_points labelled Gaussians each),
    together_v(a, b) = sum_m min(p_a(m), p_b(m)) with p the group's distribution over the
    view's masks; a and b merge when the mean over those views is >= rho (and there are
    >= min_views of them). Greedy, best pair first; merged groups pool their histograms.

    Run it on a fine grouping (e.g. mask_consensus_grouping with a high threshold) so that
    objects that touch in some views are still separate going in.
    Returns (ids (N,) relabelled by size, -1 kept; info).
    """
    ids = np.asarray(gaussian_ids, dtype=np.int64)
    if not (ids >= 0).any():
        return ids.copy(), {"groups_in": 0, "groups_out": 0, "merges": 0}
    w = np.ones(ids.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64)
    num_ids = int(ids.max()) + 1
    hists, valid = _view_mask_histograms(labels, ids, w, num_ids, min_points)
    # Validity must also pool when groups merge -> keep unweighted counts per view.
    counts = []
    for v in range(labels.shape[1]):
        col = labels[:, v]
        sel = (ids >= 0) & (col >= 0)
        counts.append(np.bincount(ids[sel], minlength=num_ids).astype(np.int64))

    score, nviews = _together_rows(hists, valid, np.arange(num_ids))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(nviews >= min_views, score / np.maximum(nviews, 1), -np.inf)
    np.fill_diagonal(mean, -np.inf)
    active = np.ones(num_ids, dtype=bool)
    parent = np.arange(num_ids)
    merges = 0
    while True:
        flat = int(np.argmax(mean))
        a, b = divmod(flat, num_ids)
        if not np.isfinite(mean[a, b]) or mean[a, b] < rho:
            break
        if a > b:
            a, b = b, a
        for v in range(len(hists)):
            hists[v][a] += hists[v][b]
            hists[v][b] = 0.0
            counts[v][a] += counts[v][b]
            counts[v][b] = 0
            valid[v][a] = counts[v][a] >= min_points
            valid[v][b] = False
        active[b] = False
        parent[parent == b] = a
        merges += 1
        mean[b, :] = -np.inf
        mean[:, b] = -np.inf
        s, n = _together_rows(hists, valid, np.array([a]))
        with np.errstate(invalid="ignore", divide="ignore"):
            row = np.where((n[0] >= min_views) & active, s[0] / np.maximum(n[0], 1), -np.inf)
        row[a] = -np.inf
        mean[a, :] = row
        mean[:, a] = row
    out = np.where(ids >= 0, parent[np.maximum(ids, 0)], -1)
    out = relabel_compact(out)
    return out, {"groups_in": int(len(np.unique(ids[ids >= 0]))), "groups_out": int(len(np.unique(out[out >= 0]))),
                 "merges": merges}


def vote_unassigned_from_masks(labels: np.ndarray, gaussian_ids: np.ndarray, mapping: Dict[Tuple[int, int], int],
                               opacity=None, min_votes: int = 1) -> np.ndarray:
    """
    Unassigned Gaussians (-1) take the majority global ID of the 2D masks they fall
    into across views (mask -> global ID from `mapping`, e.g. masks_to_global).
    Gaussians that are never inside a mapped mask stay -1.
    """
    ids = gaussian_ids.copy()
    missing = np.nonzero(ids < 0)[0]
    if missing.size == 0 or not mapping:
        return ids
    num_ids = int(max(mapping.values())) + 1
    sub = labels[missing]
    votes_g, votes_id = [], []
    for v in range(labels.shape[1]):
        col = sub[:, v].astype(np.int64)
        inside = np.nonzero(col >= 0)[0]
        if inside.size == 0:
            continue
        lut = np.full(int(col.max()) + 1, -1, dtype=np.int64)
        for (vv, m), g in mapping.items():
            if vv == v and m < lut.size:
                lut[m] = g
        gid = lut[col[inside]]
        ok = gid >= 0
        votes_g.append(inside[ok])
        votes_id.append(gid[ok])
    if not votes_g:
        return ids
    g = np.concatenate(votes_g)
    gid = np.concatenate(votes_id)
    uniq, cnt = np.unique(g * num_ids + gid, return_counts=True)
    gg, ii = uniq // num_ids, uniq % num_ids
    order = np.lexsort((ii, -cnt, gg))  # per Gaussian: most votes, ties -> smaller ID
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = gg[order][1:] != gg[order][:-1]
    sel = order[first]
    keep = cnt[sel] >= min_votes
    ids[missing[gg[sel][keep]]] = ii[sel][keep]
    return ids


def fill_unassigned_by_knn(xyz: np.ndarray, gaussian_ids: np.ndarray, k: int = 8) -> np.ndarray:
    """Remaining unassigned Gaussians take the majority ID of their k nearest assigned neighbours."""
    from scipy.spatial import cKDTree
    from scipy.stats import mode

    ids = gaussian_ids.copy()
    missing = np.nonzero(ids < 0)[0]
    assigned = np.nonzero(ids >= 0)[0]
    if missing.size == 0 or assigned.size == 0:
        return ids
    _, nn = cKDTree(xyz[assigned]).query(xyz[missing], k=min(k, assigned.size), workers=-1)
    ids[missing] = mode(ids[assigned][nn.reshape(missing.size, -1)], axis=1, keepdims=False).mode  # ties -> smaller
    return ids


def complete_gaussian_ids(labels: np.ndarray, gaussian_ids: np.ndarray, xyz: np.ndarray, opacity=None,
                          k: int = 8) -> Tuple[np.ndarray, Dict[str, float]]:
    """Every Gaussian gets an ID: 2D-mask vote first, then 3D kNN majority for the rest."""
    mapping = masks_to_global(labels, gaussian_ids, opacity=opacity)
    voted = vote_unassigned_from_masks(labels, gaussian_ids, mapping, opacity)
    done = fill_unassigned_by_knn(np.asarray(xyz, dtype=np.float32), voted, k=k)
    n = max(len(gaussian_ids), 1)
    info = {"unassigned_before": float((gaussian_ids < 0).sum() / n),
            "filled_by_mask_vote": float(((gaussian_ids < 0) & (voted >= 0)).sum() / n),
            "filled_by_knn": float(((voted < 0) & (done >= 0)).sum() / n)}
    return done, info


# ---------------------------------------------------------------------------
# Object level from multi-granularity SAM masks (whole / part / subpart, overlapping).
# ---------------------------------------------------------------------------
def hierarchy_overlaps(xyz: torch.Tensor, gaussian_ids: np.ndarray, weights: np.ndarray, labels: np.ndarray,
                       cameras: Sequence[object], hier_masks: Sequence[np.ndarray]):
    """
    Per view v: inter (G, K_v) weighted count of group g's visible Gaussians inside SAM mask k,
    gsize (G,) weighted visible Gaussians of g, msize (K_v,) weighted visible Gaussians in k
    (any group), count (G,) unweighted visible Gaussians of g.
    Visibility comes from the label matrix (labels != NOT_VISIBLE); hier_masks[v] is a bool
    (K_v, H, W) stack at any resolution (projection works in NDC).
    """
    ids = np.asarray(gaussian_ids, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    G = int(ids.max()) + 1
    out = []
    for v, (cam, masks) in enumerate(zip(cameras, hier_masks)):
        vis = np.nonzero((labels[:, v] != NOT_VISIBLE) & (ids >= 0))[0]
        K, H, W = masks.shape
        inter = np.zeros((G, K))
        msize = np.zeros(K)
        gsize = np.bincount(ids[vis], weights=w[vis], minlength=G)
        count = np.bincount(ids[vis], minlength=G)
        if vis.size and K:
            ndc, _, valid = project_points_to_camera(xyz[torch.from_numpy(vis)], cam)
            xi, yi = ndc_to_pixel_indices(ndc, W, H)
            xi, yi, valid = xi.numpy(), yi.numpy(), valid.numpy()
            g, ww = ids[vis], w[vis]
            for k in range(K):
                inside = valid & masks[k][yi, xi]
                if inside.any():
                    inter[:, k] = np.bincount(g[inside], weights=ww[inside], minlength=G)
                    msize[k] = ww[inside].sum()
        out.append({"inter": inter, "gsize": gsize, "msize": msize, "count": count})
    return out


def merge_by_containment(overlaps, gaussian_ids: np.ndarray, rho: float = 0.5, min_views: int = 3,
                         min_points: int = 20, member_cover: float = 0.6, tight: float = 0.7,
                         fragment_iou: Optional[float] = None):
    """
    Object level from multi-granularity SAM masks: join 3D groups that one SAM mask holds together
    in most views.

    In view v, mask m "holds" group g when >= member_cover of g's visible Gaussians fall in m, and
    m is tight when its held groups explain >= `tight` of the visible Gaussians in m (a keyboard
    mask held by its key clusters; not a loose region that half-covers several objects).
    Groups a, b are together in v when some tight mask holds both, and apart when both are seen
    (>= min_points each) but no tight mask holds both. They merge when together in more than rho of the
    views that see both (>= min_views). Greedy by together rate; merged groups pool their counts,
    so membership is re-evaluated as objects grow.
    This is a coarser level than the part-level IDs (merge_by_view_votes): a bowl and the food in
    it become one object if SAM's whole-object masks keep them together, which is why it is
    exported as a separate level instead of replacing the part level.

    fragment_iou: part-level repair instead. Together additionally needs a or b to be a fragment
    in that view (no SAM mask matches it with IoU >= fragment_iou), so pieces of one object
    (half a saucer, a cluster of keys) are joined while things that are objects of their own
    (noodles in a bowl, a spacebar) are not absorbed by their container.
    Returns (ids relabelled by size, info).
    """
    ids = np.asarray(gaussian_ids, dtype=np.int64)
    G = int(ids.max()) + 1
    inter = [o["inter"].copy() for o in overlaps]
    gsize = [o["gsize"].copy() for o in overlaps]
    count = [o["count"].astype(np.int64).copy() for o in overlaps]
    msize = [o["msize"] for o in overlaps]
    active = np.zeros(G, dtype=bool)
    active[np.unique(ids[ids >= 0])] = True

    def held(I, gs, ms):
        member = (I / np.maximum(gs[:, None], 1e-12)) >= member_cover          # (G, K)
        member &= active[:, None]
        explained = (I * member).sum(0) / np.maximum(ms, 1e-12)               # (K,)
        return member & (explained >= tight)[None, :]

    def score_rows(rows):
        together = np.zeros((len(rows), G))
        views = np.zeros((len(rows), G))
        for I, gs, cn, ms in zip(inter, gsize, count, msize):
            ok = (cn >= min_points) & active
            if not ok[rows].any():
                continue
            H = held(I, gs, ms).astype(np.float32)
            both = ok[rows][:, None] & ok[None, :]
            tog = (H[rows] @ H.T) > 0 if H.shape[1] else np.zeros((len(rows), G), bool)
            if fragment_iou is not None:
                if H.shape[1]:
                    iou = (I / np.maximum(gs[:, None] + ms[None, :] - I, 1e-12)).max(1)
                else:
                    iou = np.zeros(G)
                frag = iou < fragment_iou
                tog &= frag[rows][:, None] | frag[None, :]
            together += both & tog
            views += both
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = together / np.maximum(views, 1)
        return np.where((views >= min_views) & (rate > rho), rate, -np.inf)  # strict majority

    S = score_rows(np.arange(G))
    S[~active, :] = -np.inf
    S[:, ~active] = -np.inf
    np.fill_diagonal(S, -np.inf)
    parent = np.arange(G)
    merges = []
    while True:
        flat = int(np.argmax(S))
        a, b = divmod(flat, G)
        if not np.isfinite(S[a, b]):
            break
        merges.append((int(a), int(b), float(S[a, b])))
        for v in range(len(inter)):
            inter[v][a] += inter[v][b]; inter[v][b] = 0
            gsize[v][a] += gsize[v][b]; gsize[v][b] = 0
            count[v][a] += count[v][b]; count[v][b] = 0
        active[b] = False
        parent[parent == b] = a
        S[b, :] = -np.inf
        S[:, b] = -np.inf
        row = score_rows(np.array([a]))[0]
        row[~active] = -np.inf
        row[a] = -np.inf
        S[a, :] = row
        S[:, a] = row
    out = relabel_compact(np.where(ids >= 0, parent[np.maximum(ids, 0)], -1))
    return out, {"groups_in": int(len(np.unique(ids[ids >= 0]))), "groups_out": int(len(np.unique(out[out >= 0]))),
                 "merges": len(merges), "merge_log": merges}
