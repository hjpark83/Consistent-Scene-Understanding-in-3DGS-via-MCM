from typing import Dict

import torch
import torch.nn.functional as F
import numpy as np
from utils.graphics_utils import getProjectionMatrix
from segmentation.feature_field_dataset import FeatureFieldViewData
from collections import defaultdict


def _as_tensor(value, device, dtype=torch.float32):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(value), device=device, dtype=dtype)


def camera_world_to_view(camera, device):
    """
    Row-vector world->view matrix (4, 4) such that p_cam_h = p_world_h @ W.

    3DGS stores ``camera.R`` *transposed* (R = qvec2rotmat(q).T, i.e. the
    camera-to-world rotation) and builds ``world_view_transform`` from it.
    We reuse that exact matrix when available so lifting is guaranteed to
    agree with the rasterizer (including any trans/scale applied by the scene).
    """
    world_view = getattr(camera, "world_view_transform", None)
    if isinstance(world_view, torch.Tensor):
        return world_view.to(device=device, dtype=torch.float32)
    R = _as_tensor(camera.R, device)  # camera-to-world rotation (3DGS convention)
    T = _as_tensor(camera.T, device)
    W = torch.eye(4, device=device, dtype=torch.float32)
    W[:3, :3] = R  # p_cam = R^T p + T  ->  row form: p @ R + T
    W[3, :3] = T
    return W


def camera_full_projection(camera, device):
    """Row-vector world->clip matrix (4, 4), identical to the rasterizer's."""
    full_proj = getattr(camera, "full_proj_transform", None)
    if isinstance(full_proj, torch.Tensor):
        return full_proj.to(device=device, dtype=torch.float32)
    znear = float(getattr(camera, "znear", 0.01))
    zfar = float(getattr(camera, "zfar", 100.0))
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=camera.FoVx, fovY=camera.FoVy).to(device)
    return camera_world_to_view(camera, device) @ proj.T


def camera_forward_world(camera, device):
    """Unit optical axis (+Z of the camera) expressed in world coordinates."""
    # Third column of the row-form world->view rotation = camera z-axis in world.
    forward = camera_world_to_view(camera, device)[:3, 2]
    return F.normalize(forward, dim=0)


def project_points_to_camera(points_3d, camera):
    """
    Project world points with the same convention as the Gaussian rasterizer.

    Returns NDC coordinates (N, 2) in [-1, 1] for visible points (x right,
    y down as in 3DGS), camera-space depth (N,) and a visibility mask (N,).
    """
    device = points_3d.device
    points_3d = points_3d.float()
    ones = torch.ones(points_3d.shape[0], 1, device=device, dtype=points_3d.dtype)
    points_h = torch.cat([points_3d, ones], dim=1)  # (N, 4)

    depths = (points_h @ camera_world_to_view(camera, device))[:, 2]
    points_clip = points_h @ camera_full_projection(camera, device)
    points_2d = points_clip[:, :2] / (points_clip[:, 3:4] + 1e-7)

    in_bounds = (points_2d.abs() <= 1.0).all(dim=1)
    valid_mask = (depths > 0.01) & in_bounds

    return points_2d, depths, valid_mask


def ndc_to_pixel_indices(points_2d, width, height):
    """
    Convert NDC to integer pixel indices with the rasterizer's ndc2Pix
    convention: pix = ((ndc + 1) * S - 1) / 2. Out-of-range values are clamped;
    callers must combine with the visibility mask from project_points_to_camera.
    """
    xs = ((points_2d[:, 0] + 1.0) * width - 1.0) * 0.5
    ys = ((points_2d[:, 1] + 1.0) * height - 1.0) * 0.5
    xi = torch.clamp(xs.round().long(), 0, width - 1)
    yi = torch.clamp(ys.round().long(), 0, height - 1)
    return xi, yi


def compute_visibility_weights(points_3d, camera, depths, valid_mask):
    
    N = points_3d.shape[0]
    device = points_3d.device
    weights = torch.zeros(N, device=device)

    if valid_mask.sum() == 0:
        return weights

    # Depth-based weight: inverse depth normalized to [0, 1].
    valid_depths = depths[valid_mask]
    depth_weights = 1.0 / (valid_depths + 1e-6)
    depth_weights = depth_weights / (depth_weights.max() + 1e-6)

    # Viewing-angle weight: points near the optical axis get higher weight.
    camera_center = _as_tensor(camera.camera_center, device)
    view_directions = F.normalize(points_3d[valid_mask].float() - camera_center, p=2, dim=1)
    # 3DGS/COLMAP cameras look down +Z.
    camera_forward = camera_forward_world(camera, device)

    # Cosine similarity: 1 = forward, 0 = side, -1 = back
    cos_angles = torch.sum(view_directions * camera_forward, dim=1)  # (N_valid,)
    angle_weights = torch.clamp(cos_angles, 0.0, 1.0)  # Ignore back-facing

    # Combine weights
    combined_weights = depth_weights * angle_weights
    weights[valid_mask] = combined_weights

    return weights


def compute_mask_lifting_weights(points_3d, camera, depths, valid_mask):
    weights = compute_visibility_weights(points_3d, camera, depths, valid_mask)
    if valid_mask.any():
        valid_weights = weights[valid_mask]
        if valid_weights.max() <= 1e-8:
            weights[valid_mask] = 1.0
        else:
            weights[valid_mask] = torch.clamp(valid_weights, min=1e-3)
    return weights


def sample_features_at_points(features_2d, points_2d, image_size):
    features = features_2d.permute(2, 0, 1).unsqueeze(0)
    grid = points_2d.unsqueeze(0).unsqueeze(2)

    sampled = F.grid_sample(
        features,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.squeeze(0).squeeze(2).T


def _sample_mask_region_features(
    points_2d: torch.Tensor,
    mask_indices: torch.Tensor,
    mask_features: torch.Tensor,
    width: int,
    height: int,
):
    if mask_features.shape[0] == 0:
        feature_dim = mask_features.shape[1] if mask_features.dim() == 2 else 0
        return (
            torch.zeros(points_2d.shape[0], feature_dim, device=points_2d.device),
            torch.zeros(points_2d.shape[0], dtype=torch.bool, device=points_2d.device),
            torch.full((points_2d.shape[0],), -1, dtype=torch.long, device=points_2d.device),
        )

    xi, yi = ndc_to_pixel_indices(points_2d, width, height)

    region_indices = mask_indices[yi, xi]
    has_region = region_indices >= 0
    feature_dim = mask_features.shape[1]

    sampled = torch.zeros(points_2d.shape[0], feature_dim, device=mask_features.device)
    if has_region.any():
        sampled[has_region] = mask_features[region_indices[has_region]]

    return sampled, has_region, region_indices


def _sample_mask_region_ids(
    points_2d: torch.Tensor,
    mask_indices: torch.Tensor,
    width: int,
    height: int,
):
    xi, yi = ndc_to_pixel_indices(points_2d, width, height)
    region_indices = mask_indices[yi, xi]
    return region_indices, region_indices >= 0


def compute_area_vote_weights(mask_areas, local_mask_ids, area_alpha=0.5, max_weight=4.0):
    if mask_areas is None or mask_areas.numel() == 0 or float(area_alpha) <= 0.0:
        return torch.ones_like(local_mask_ids, dtype=torch.float32)

    valid_area_mask = mask_areas > 0
    if not valid_area_mask.any():
        return torch.ones_like(local_mask_ids, dtype=torch.float32)

    reference_area = torch.median(mask_areas[valid_area_mask].float()).clamp_min(1.0)
    safe_ids = local_mask_ids.clamp(0, mask_areas.shape[0] - 1)
    local_areas = mask_areas[safe_ids].float().clamp_min(1.0)
    weights = torch.pow(reference_area / local_areas, float(area_alpha))
    max_weight = max(1.0, float(max_weight))
    return torch.clamp(weights, min=1.0 / max_weight, max=max_weight)


class SparseVoteAccumulator:
    """
    Accumulates (point, id) -> (summed weight, raw count) votes as tensors.

    Votes are stored as flat int64 keys ``point * num_ids + id`` and coalesced
    with torch.unique once enough entries are pending, so memory stays bounded
    by the number of distinct (point, id) pairs.
    """

    def __init__(self, num_ids: int, device, coalesce_threshold: int = 8_000_000):
        self.num_ids = int(max(1, num_ids))
        self.device = device
        self.coalesce_threshold = int(coalesce_threshold)
        self._keys = []
        self._scores = []
        self._counts = []
        self._pending = 0

    def add(self, point_indices: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
        if point_indices.numel() == 0:
            return
        keys = point_indices.to(self.device).long() * self.num_ids + ids.to(self.device).long()
        self._keys.append(keys)
        self._scores.append(weights.to(self.device).float())
        self._counts.append(torch.ones_like(keys))
        self._pending += int(keys.numel())
        if self._pending >= self.coalesce_threshold:
            self._coalesce()

    def _coalesce(self) -> None:
        if len(self._keys) <= 1 and self._pending == 0:
            return
        keys = torch.cat(self._keys)
        scores = torch.cat(self._scores)
        counts = torch.cat(self._counts)
        unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        summed_scores = torch.zeros(unique_keys.shape[0], device=self.device).index_add_(0, inverse, scores)
        summed_counts = torch.zeros(unique_keys.shape[0], dtype=torch.long, device=self.device).index_add_(0, inverse, counts)
        self._keys = [unique_keys]
        self._scores = [summed_scores]
        self._counts = [summed_counts]
        self._pending = 0

    def result(self):
        """Return (point_indices, ids, summed_scores, raw_counts) sorted by key."""
        if not self._keys:
            empty_long = torch.zeros(0, dtype=torch.long, device=self.device)
            return empty_long, empty_long, torch.zeros(0, device=self.device), empty_long
        if self._pending > 0 or len(self._keys) > 1:
            self._coalesce()
        keys = self._keys[0]
        return keys // self.num_ids, keys % self.num_ids, self._scores[0], self._counts[0]


def resolve_mask_id_votes(
    accumulator: SparseVoteAccumulator,
    num_points: int,
    min_count: int = 1,
    min_score_ratio: float = 0.0,
    min_margin: float = 0.0,
):
    """
    Per-point arg-max over accumulated ID votes with confidence filtering.

    A point receives the ID with the highest summed vote weight if its raw vote
    count >= min_count, best/total >= min_score_ratio and
    (best - second)/total >= min_margin. Ties are broken toward the smaller ID.
    Returns (mask_ids (num_points,) long with -1 = unassigned, num_rejected).
    """
    point_indices, ids, scores, counts = accumulator.result()
    device = point_indices.device
    mask_ids = torch.full((num_points,), -1, dtype=torch.long, device=device)
    if point_indices.numel() == 0:
        return mask_ids, 0

    totals = torch.zeros(num_points, device=device).index_add_(0, point_indices, scores)

    # Group by point, highest score first inside each group (stable -> smaller id wins ties).
    order = torch.argsort(scores, descending=True, stable=True)
    order = order[torch.argsort(point_indices[order], stable=True)]
    points_sorted = point_indices[order]
    ids_sorted = ids[order]
    scores_sorted = scores[order]
    counts_sorted = counts[order]

    group_start = torch.ones_like(points_sorted, dtype=torch.bool)
    group_start[1:] = points_sorted[1:] != points_sorted[:-1]
    best_pos = torch.where(group_start)[0]
    best_points = points_sorted[best_pos]
    best_scores = scores_sorted[best_pos]

    next_pos = torch.clamp(best_pos + 1, max=points_sorted.shape[0] - 1)
    has_second = (best_pos + 1 < points_sorted.shape[0]) & (points_sorted[next_pos] == best_points)
    second_scores = torch.where(has_second, scores_sorted[next_pos], torch.zeros_like(best_scores))

    point_totals = torch.clamp(totals[best_points], min=1e-6)
    accept = (
        (counts_sorted[best_pos] >= int(min_count))
        & (best_scores / point_totals >= float(min_score_ratio))
        & ((best_scores - second_scores) / point_totals >= float(min_margin))
    )
    mask_ids[best_points[accept]] = ids_sorted[best_pos[accept]]
    return mask_ids, int((~accept).sum().item())


def _clear_view_device_cache(view_data: FeatureFieldViewData, device) -> None:
    cache = getattr(view_data, "_device_cache", None)
    if isinstance(cache, dict):
        cache.pop(str(device), None)


def _pixel_indices_from_ndc(points_2d: torch.Tensor, width: int, height: int):
    return ndc_to_pixel_indices(points_2d, width, height)


def build_projection_depth_buffer(
    points_3d: torch.Tensor,
    camera,
    width: int,
    height: int,
    batch_size: int = 30000,
):
    depth_buffer = torch.full((height * width,), float("inf"), device=points_3d.device)
    n_points = int(points_3d.shape[0])

    for start_idx in range(0, n_points, batch_size):
        end_idx = min(start_idx + batch_size, n_points)
        points_2d, depths, valid = project_points_to_camera(points_3d[start_idx:end_idx], camera)
        if not valid.any():
            continue
        xi, yi = _pixel_indices_from_ndc(points_2d, width, height)
        flat = (yi[valid] * width + xi[valid]).long()
        depth_values = depths[valid].float()
        depth_buffer.scatter_reduce_(0, flat, depth_values, reduce="amin", include_self=True)

    return depth_buffer.view(height, width)


def apply_zbuffer_visibility(
    points_2d: torch.Tensor,
    depths: torch.Tensor,
    valid_mask: torch.Tensor,
    depth_buffer: torch.Tensor,
    width: int,
    height: int,
    abs_tolerance: float = 0.02,
    rel_tolerance: float = 0.03,
):
    if depth_buffer is None:
        return valid_mask

    xi, yi = _pixel_indices_from_ndc(points_2d, width, height)
    nearest_depth = depth_buffer[yi, xi]
    tolerance = float(abs_tolerance) + float(rel_tolerance) * torch.clamp(nearest_depth, min=0.0)
    visible = torch.isfinite(nearest_depth) & (depths <= nearest_depth + tolerance)
    return valid_mask & visible


def lift_dino_features_to_gaussians(
    gaussians_xyz,
    cameras,
    dino_features_2d,
    variance_threshold=0.15,
    min_views=3,
    max_views=100,  
    reduce_dim=None,  
    variance_alpha=3.0,  
    log_hist_bins=10,
):
    
    N = gaussians_xyz.shape[0]
    num_views_total = len(cameras)
    feature_dim = next(iter(dino_features_2d.values())).shape[-1]

    if num_views_total > max_views:
        step = num_views_total // max_views
        sampled_view_indices = list(range(0, num_views_total, step))[:max_views]
        cameras = [cameras[i] for i in sampled_view_indices]
        dino_features_2d = {i: dino_features_2d[sampled_view_indices[i]] for i in range(len(sampled_view_indices))}

    accumulated_features = torch.zeros(N, feature_dim).cuda() 
    accumulated_weights = torch.zeros(N, 1).cuda()  

    feature_sum = torch.zeros(N, feature_dim)  # E[X]
    feature_sq_sum = torch.zeros(N, feature_dim)  # E[X²]
    view_count = torch.zeros(N)  # number of views

    for view_idx, camera in enumerate(cameras):
        # Process in smaller batches to avoid OOM
        batch_size = 30000
        num_batches = (N + batch_size - 1) // batch_size

        sampled_features_full = torch.zeros(N, feature_dim)
        weights_full = torch.zeros(N)  
        valid_mask_full = torch.zeros(N, dtype=torch.bool) 

        features_2d = dino_features_2d[view_idx].cuda()  # Load feature map once per view
        image_size = (camera.image_height, camera.image_width)

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, N)
            batch_xyz = gaussians_xyz[start_idx:end_idx]

            # 1. Project 3D points to 2D (batch)
            points_2d_batch, depths_batch, valid_mask_batch = project_points_to_camera(batch_xyz, camera)

            # 2. Compute weights (batch)
            weights_batch = compute_visibility_weights(batch_xyz, camera, depths_batch, valid_mask_batch)

            # 3. Sample features from 2D feature map (batch)
            sampled_features_batch = sample_features_at_points(
                features_2d,
                points_2d_batch,
                image_size
            )  # (batch_size, D)

            # Store batch results in CPU tensors
            sampled_features_full[start_idx:end_idx] = sampled_features_batch.cpu()
            weights_full[start_idx:end_idx] = weights_batch.cpu()
            valid_mask_full[start_idx:end_idx] = valid_mask_batch.cpu()

            # Clean up GPU memory after each batch
            del points_2d_batch, depths_batch, valid_mask_batch, weights_batch, sampled_features_batch
            torch.cuda.empty_cache()

        valid_indices = torch.where(valid_mask_full)[0] 
        valid_features = sampled_features_full[valid_indices] 

        feature_sum[valid_indices] += valid_features
        feature_sq_sum[valid_indices] += valid_features ** 2
        view_count[valid_indices] += 1

        weighted_features = sampled_features_full * weights_full.unsqueeze(1)
        accumulated_features += weighted_features.cuda()
        accumulated_weights += weights_full.unsqueeze(1).cuda()  

        del features_2d, sampled_features_full, weights_full, valid_mask_full, weighted_features
        del valid_features, valid_indices
        torch.cuda.empty_cache()

    # 5. Normalize by total weights (already on GPU)
    gaussian_features = accumulated_features / (accumulated_weights + 1e-6)

    if reduce_dim is not None and reduce_dim < feature_dim:
        features_cpu = gaussian_features.cpu()

        # Center the data
        mean_features = features_cpu.mean(dim=0)
        centered_features = features_cpu - mean_features

        # Compute covariance matrix (D x D)
        cov_matrix = torch.mm(centered_features.T, centered_features) / (N - 1)

        # Eigenvalue decomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)

        # Sort by eigenvalues (descending)
        idx = eigenvalues.argsort(descending=True)
        eigenvectors = eigenvectors[:, idx]

        # Take top reduce_dim components
        pca_components = eigenvectors[:, :reduce_dim]  # (D, reduce_dim)

        # Project features to lower dimension
        reduced_features = torch.mm(centered_features, pca_components)  # (N, reduce_dim)

        # Move back to GPU
        gaussian_features = reduced_features.cuda()
        feature_dim = reduce_dim

        del features_cpu, mean_features, centered_features, cov_matrix
        del eigenvalues, eigenvectors, pca_components, reduced_features

    feature_mean = feature_sum / (view_count.unsqueeze(1) + 1e-6)  # (N, D)
    feature_var = (feature_sq_sum / (view_count.unsqueeze(1) + 1e-6)) - (feature_mean ** 2)  # (N, D)

    # Average variance across feature dimensions
    feature_variance = feature_var.mean(dim=1)  # (N,)
    feature_variance[view_count < min_views] = float('inf')  # Mark unreliable

    # 7. Reliable mask based on variance and visibility (on CPU)
    reliable_mask = (feature_variance < variance_threshold) & (view_count >= min_views)

    # Soft reliability weighting (higher variance -> lower weight)
    feature_variance_clamped = torch.clamp(feature_variance, min=0.0)
    reliability_weights = torch.exp(-variance_alpha * feature_variance_clamped)
    reliability_weights[view_count < min_views] = 0.0
    reliability_weights = torch.clamp(reliability_weights, 0.0, 1.0)

    feature_variance = feature_variance.cuda()
    reliability_weights = reliability_weights.cuda()
    reliable_mask = reliable_mask.cuda()

    # Statistics
    stats = {
        'total_points': N,
        'reliable_points': reliable_mask.sum().item(),
        'reliability_ratio': (reliable_mask.sum() / N).item(),
        'mean_variance': feature_variance.mean().item(),
        'mean_view_count': view_count.float().mean().item(),
        'mean_weight': reliability_weights.mean().item(),
    }

    return gaussian_features, reliability_weights, stats


def _build_signature_matrix(all_mask_descriptors, mask_geometry_signatures):
    """
    Binary CSR matrix (num_masks, num_signature_points) of geometry signatures
    and per-mask signature sizes (0 = no signature).
    """
    from scipy import sparse

    n_masks = len(all_mask_descriptors)
    rows, cols = [], []
    if mask_geometry_signatures:
        for idx, desc in enumerate(all_mask_descriptors):
            signature = mask_geometry_signatures.get((desc["view_idx"], desc["local_mask_id"]))
            if signature:
                rows.extend([idx] * len(signature))
                cols.extend(signature)
    if not rows:
        return None, np.zeros(n_masks, dtype=np.int64)

    unique_cols, col_index = np.unique(np.asarray(cols, dtype=np.int64), return_inverse=True)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (np.asarray(rows, dtype=np.int64), col_index)),
        shape=(n_masks, unique_cols.shape[0]),
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    sizes = np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)
    return matrix, sizes


def _pairwise_geometry_overlap(signature_matrix, signature_sizes, idx_a, idx_b, chunk_size=200000):
    """|S_a ∩ S_b| / min(|S_a|, |S_b|) for paired index arrays (0 if either is empty)."""
    overlap = np.zeros(len(idx_a), dtype=np.float64)
    if signature_matrix is None or len(idx_a) == 0:
        return overlap
    valid = (signature_sizes[idx_a] > 0) & (signature_sizes[idx_b] > 0)
    if not valid.any():
        return overlap
    a = np.asarray(idx_a)[valid]
    b = np.asarray(idx_b)[valid]
    intersection = np.empty(a.shape[0], dtype=np.float64)
    for start in range(0, a.shape[0], chunk_size):
        stop = start + chunk_size
        product = signature_matrix[a[start:stop]].multiply(signature_matrix[b[start:stop]])
        intersection[start:stop] = np.asarray(product.sum(axis=1)).ravel()
    overlap[valid] = intersection / np.maximum(1, np.minimum(signature_sizes[a], signature_sizes[b]))
    return overlap


def build_cross_view_matching_graph(
    all_mask_descriptors,
    similarity_threshold=0.7,
    same_view_threshold=None,
    max_view_gap=None,
    topk_per_mask=3,
    one_to_one_per_view_pair=True,
    mask_geometry_signatures=None,
    geometry_weight=0.35,
    geometry_threshold=0.05,
    geometry_semantic_floor=0.60,
    prevent_view_conflicts=True,
    split_disconnected_geometry=True,
):
    n_masks = len(all_mask_descriptors)

    edges = []
    geometry_bridge_edges = []

    per_mask_edges = defaultdict(list)
    view_pair_edges = defaultdict(list)

    if n_masks == 0:
        return {}, 0

    # --- Candidate edges (vectorized; same semantics as the original pairwise loop) ---
    mask_features = torch.stack([desc["feature"].detach().float().cpu() for desc in all_mask_descriptors])
    normed_features = F.normalize(mask_features, p=2, dim=1, eps=1e-8)
    view_ids = np.asarray([desc["view_idx"] for desc in all_mask_descriptors], dtype=np.int64)
    signature_matrix, signature_sizes = _build_signature_matrix(all_mask_descriptors, mask_geometry_signatures)
    has_signature = signature_sizes > 0

    # Smallest similarity that can still yield an accepted edge.
    min_similarity = float(similarity_threshold)
    if signature_matrix is not None:
        min_similarity = min(min_similarity, float(geometry_semantic_floor))
    if same_view_threshold is not None:
        min_similarity = min(min_similarity, float(same_view_threshold))

    cand_i, cand_j, cand_sim = [], [], []
    block = 1024
    for start in range(0, n_masks, block):
        stop = min(start + block, n_masks)
        sim_block = (normed_features[start:stop] @ normed_features.T).numpy()
        rows, cols = np.nonzero(sim_block >= min_similarity)  # row-major -> lexicographic (i, j)
        keep = cols > rows + start
        rows, cols = rows[keep], cols[keep]
        cand_i.append(rows + start)
        cand_j.append(cols)
        cand_sim.append(sim_block[rows, cols].astype(np.float64))
    cand_i = np.concatenate(cand_i)
    cand_j = np.concatenate(cand_j)
    cand_sim = np.concatenate(cand_sim)

    same_view = view_ids[cand_i] == view_ids[cand_j]
    keep = np.ones(cand_i.shape[0], dtype=bool)
    if same_view_threshold is None:
        keep &= ~same_view
    if max_view_gap is not None and max_view_gap > 0:
        keep &= same_view | (np.abs(view_ids[cand_i] - view_ids[cand_j]) <= max_view_gap)
    cand_i, cand_j, cand_sim, same_view = cand_i[keep], cand_j[keep], cand_sim[keep], same_view[keep]

    thresholds = np.where(
        same_view,
        float(same_view_threshold) if same_view_threshold is not None else np.inf,
        float(similarity_threshold),
    )
    has_geometry = (~same_view) & has_signature[cand_i] & has_signature[cand_j]
    geometry_overlap = np.zeros(cand_i.shape[0], dtype=np.float64)
    if has_geometry.any():
        geometry_overlap[has_geometry] = _pairwise_geometry_overlap(
            signature_matrix, signature_sizes, cand_i[has_geometry], cand_j[has_geometry]
        )

    strong_geometry = (geometry_overlap >= geometry_threshold) & (cand_sim >= geometry_semantic_floor)
    accept = np.where(
        has_geometry,
        ((cand_sim > thresholds) & (geometry_overlap > 0.0)) | strong_geometry,
        cand_sim > thresholds,
    )
    edge_scores = np.where(
        has_geometry,
        (1.0 - geometry_weight) * cand_sim + geometry_weight * geometry_overlap,
        cand_sim,
    )
    is_bridge = has_geometry & strong_geometry

    for k in np.nonzero(accept)[0]:
        i, j = int(cand_i[k]), int(cand_j[k])
        edge = (i, j, float(edge_scores[k]), float(cand_sim[k]), float(geometry_overlap[k]))
        if is_bridge[k]:
            # Keep strong 3D co-visibility links even if top-k / view-pair
            # pruning would otherwise discard them. These bridge edges are
            # what let short per-view tracks form long object-consistent IDs.
            geometry_bridge_edges.append(edge)
        if one_to_one_per_view_pair and not same_view[k]:
            view_key = (int(min(view_ids[i], view_ids[j])), int(max(view_ids[i], view_ids[j])))
            view_pair_edges[view_key].append(edge)
        else:
            edges.append(edge)

    if one_to_one_per_view_pair:
        for _, candidates in view_pair_edges.items():
            used_i = set()
            used_j = set()
            for i, j, score, similarity, geometry_overlap in sorted(candidates, key=lambda x: x[2], reverse=True):
                if i in used_i or j in used_j:
                    continue
                edges.append((i, j, score, similarity, geometry_overlap))
                used_i.add(i)
                used_j.add(j)

    if topk_per_mask is not None and topk_per_mask > 0:
        for edge in edges:
            i, j = edge[0], edge[1]
            per_mask_edges[i].append(edge)
            per_mask_edges[j].append(edge)
        keep = set()
        for mask_edges in per_mask_edges.values():
            for edge in sorted(mask_edges, key=lambda x: x[2], reverse=True)[:topk_per_mask]:
                keep.add(edge)
        edges = list(keep)

    if geometry_bridge_edges:
        edge_set = set(edges)
        for edge in geometry_bridge_edges:
            if edge not in edge_set:
                edges.append(edge)
                edge_set.add(edge)

    parent = list(range(n_masks))
    cluster_views = [{all_mask_descriptors[i]["view_idx"]} for i in range(n_masks)]

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])  # Path compression
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            if prevent_view_conflicts and cluster_views[px].intersection(cluster_views[py]):
                return False
            parent[px] = py
            cluster_views[py].update(cluster_views[px])
            return True
        return False

    # Sort edges by similarity (descending) for greedy matching
    edges.sort(key=lambda x: x[2], reverse=True)

    accepted_edges = 0
    skipped_conflicts = 0
    for i, j, score, similarity, geometry_overlap in edges:
        if union(i, j):
            accepted_edges += 1
        else:
            skipped_conflicts += 1

    # Extract clusters
    clusters = defaultdict(list)
    for i in range(n_masks):
        root = find(i)
        clusters[root].append(i)

    def _split_cluster_by_geometry(cluster_members):
        if (
            not split_disconnected_geometry
            or not mask_geometry_signatures
            or len(cluster_members) <= 2
        ):
            return [cluster_members]

        local_parent = {idx: idx for idx in cluster_members}
        local_views = {idx: {all_mask_descriptors[idx]["view_idx"]} for idx in cluster_members}

        def local_find(x):
            if local_parent[x] != x:
                local_parent[x] = local_find(local_parent[x])
            return local_parent[x]

        def local_union(a, b):
            ra, rb = local_find(a), local_find(b)
            if ra == rb:
                return
            if prevent_view_conflicts and local_views[ra].intersection(local_views[rb]):
                return
            local_parent[ra] = rb
            local_views[rb].update(local_views[ra])

        # Pairwise overlaps / similarities for this cluster, computed once.
        members = np.asarray(cluster_members, dtype=np.int64)
        member_sizes = signature_sizes[members]
        if signature_matrix is None:
            overlaps = np.zeros((len(members), len(members)), dtype=np.float64)
        else:
            member_rows = signature_matrix[members]
            intersections = (member_rows @ member_rows.T).toarray()
            min_sizes = np.maximum(1, np.minimum(member_sizes[:, None], member_sizes[None, :]))
            overlaps = np.where(
                (member_sizes[:, None] > 0) & (member_sizes[None, :] > 0),
                intersections / min_sizes,
                0.0,
            )
        member_features = normed_features[torch.from_numpy(members)]
        similarities = (member_features @ member_features.T).numpy()
        member_views = view_ids[members]
        member_has_sig = has_signature[members]

        high_semantic_threshold = max(0.90, similarity_threshold + 0.15)
        for a_pos, idx_a in enumerate(cluster_members):
            for b_pos in range(a_pos + 1, len(cluster_members)):
                idx_b = cluster_members[b_pos]
                if member_views[a_pos] == member_views[b_pos]:
                    continue
                if overlaps[a_pos, b_pos] >= geometry_threshold:
                    local_union(idx_a, idx_b)
                    continue
                if not (member_has_sig[a_pos] and member_has_sig[b_pos]):
                    if similarities[a_pos, b_pos] >= high_semantic_threshold:
                        local_union(idx_a, idx_b)

        split_groups = defaultdict(list)
        for idx in cluster_members:
            split_groups[local_find(idx)].append(idx)
        return sorted(split_groups.values(), key=lambda members: min(members))

    # Assign global IDs
    local_to_global_map = {}
    global_mask_id = 0

    ordered_clusters = sorted(clusters.values(), key=lambda members: min(members))
    split_cluster_count = 0
    refined_clusters = []
    for cluster_members_indices in ordered_clusters:
        split_clusters = _split_cluster_by_geometry(cluster_members_indices)
        if len(split_clusters) > 1:
            split_cluster_count += 1
        refined_clusters.extend(split_clusters)

    ordered_clusters = sorted(refined_clusters, key=lambda members: min(members))
    for cluster_members_indices in ordered_clusters:
        for idx in cluster_members_indices:
            desc = all_mask_descriptors[idx]
            key = (desc['view_idx'], desc['local_mask_id'])
            local_to_global_map[key] = global_mask_id
        global_mask_id += 1

    return local_to_global_map, global_mask_id


def build_mask_geometry_signatures(
    gaussians_xyz,
    view_entries,
    max_sample_points=120000,
    max_points_per_mask=2048,
    min_points_per_mask=8,
    use_zbuffer_visibility=True,
    zbuffer_abs_tolerance=0.02,
    zbuffer_rel_tolerance=0.03,
):
    device = gaussians_xyz.device
    n_points = int(gaussians_xyz.shape[0])
    if n_points == 0 or not view_entries:
        return {}

    sample_count = min(n_points, int(max_sample_points))
    if sample_count <= 0:
        return {}

    if sample_count == n_points:
        sample_indices = torch.arange(n_points, device=device)
    else:
        sample_indices = torch.linspace(
            0,
            n_points - 1,
            steps=sample_count,
            device=device,
        ).long()
    sample_xyz = gaussians_xyz[sample_indices]
    sample_indices_cpu = sample_indices.detach().cpu().numpy()

    signatures = {}

    batch_size = 30000
    for view_idx, (cam_idx, camera, view_data) in enumerate(view_entries):
        tensors_on_device = view_data.to_device(device)
        mask_indices = tensors_on_device["mask_indices"].long()
        num_masks = int(tensors_on_device["features"].shape[0])
        per_mask = [set() for _ in range(num_masks)]
        depth_buffer = None
        if use_zbuffer_visibility:
            depth_buffer = build_projection_depth_buffer(
                sample_xyz,
                camera,
                view_data.width,
                view_data.height,
                batch_size=batch_size,
            )

        for start_idx in range(0, sample_count, batch_size):
            end_idx = min(start_idx + batch_size, sample_count)
            points_2d, depths, valid_mask = project_points_to_camera(sample_xyz[start_idx:end_idx], camera)
            valid_mask = apply_zbuffer_visibility(
                points_2d,
                depths,
                valid_mask,
                depth_buffer,
                view_data.width,
                view_data.height,
                abs_tolerance=zbuffer_abs_tolerance,
                rel_tolerance=zbuffer_rel_tolerance,
            )
            region_ids, has_region = _sample_mask_region_ids(
                points_2d,
                mask_indices,
                view_data.width,
                view_data.height,
            )
            valid = (valid_mask & has_region).detach().cpu().numpy()
            if not valid.any():
                continue

            region_ids_cpu = region_ids.detach().cpu().numpy()
            batch_sample_ids = sample_indices_cpu[start_idx:end_idx]
            for local_mask_id in np.unique(region_ids_cpu[valid]):
                if local_mask_id < 0 or local_mask_id >= num_masks:
                    continue
                current = per_mask[int(local_mask_id)]
                if len(current) >= max_points_per_mask:
                    continue
                ids = batch_sample_ids[valid & (region_ids_cpu == local_mask_id)]
                remaining = max_points_per_mask - len(current)
                if ids.shape[0] > remaining:
                    stride = max(1, int(np.ceil(ids.shape[0] / remaining)))
                    ids = ids[::stride][:remaining]
                current.update(int(x) for x in ids)

            del points_2d, depths, valid_mask, region_ids, has_region
            torch.cuda.empty_cache()

        for local_mask_id, signature in enumerate(per_mask):
            if len(signature) >= min_points_per_mask:
                signatures[(view_idx, local_mask_id)] = frozenset(signature)

        del mask_indices, depth_buffer
        _clear_view_device_cache(view_data, device)
        torch.cuda.empty_cache()

    return signatures


def refine_matching_with_multiview_consensus(
    local_to_global_map,
    all_mask_descriptors,
    view_entries,
    min_consensus_views=2
):
    # Group masks by global ID
    global_to_locals = defaultdict(list)
    for (view_idx, local_mask_id), global_id in local_to_global_map.items():
        global_to_locals[global_id].append((view_idx, local_mask_id))

    # Check how many different views each global object appears in
    refined_mapping = {}
    new_global_id = 0

    for global_id, local_masks in global_to_locals.items():
        # Count unique views
        unique_views = len(set(view_idx for view_idx, _ in local_masks))

        # If appears in enough views, keep the global ID
        if unique_views >= min_consensus_views or len(local_masks) >= 3:
            for view_idx, local_mask_id in local_masks:
                refined_mapping[(view_idx, local_mask_id)] = new_global_id
            new_global_id += 1
        else:
            # Assign separate IDs (treat as different objects)
            for view_idx, local_mask_id in local_masks:
                refined_mapping[(view_idx, local_mask_id)] = new_global_id
                new_global_id += 1

    return refined_mapping, new_global_id


def lift_feature_field_masks_to_gaussians(
    gaussians_xyz,
    cameras,
    feature_field_views: Dict[str, FeatureFieldViewData],
    variance_threshold=0.05,
    min_views=2,
    variance_alpha=2.0,
    log_hist_bins=10,
    use_improved_matching=True,
    min_consensus_views=2,
    matching_threshold=0.7,
    same_view_matching_threshold=None,
    use_multiview_refinement=False,
    filter_mask_ids_by_reliability=False,
    matching_max_view_gap=10,
    matching_topk_per_mask=3,
    matching_one_to_one=True,
    use_geometry_matching=True,
    matching_geometry_sample_points=120000,
    matching_geometry_max_points_per_mask=2048,
    matching_geometry_weight=0.35,
    matching_geometry_threshold=0.05,
    matching_geometry_semantic_floor=0.60,
    prevent_view_conflicts=True,
    use_zbuffer_visibility=True,
    zbuffer_abs_tolerance=0.02,
    zbuffer_rel_tolerance=0.03,
    mask_vote_area_alpha=0.5,
    mask_vote_max_weight=4.0,
    mask_vote_min_count=1,
    mask_vote_min_score_ratio=0.0,
    mask_vote_min_margin=0.0,
):
    device = gaussians_xyz.device
    N = gaussians_xyz.shape[0]

    view_entries = []
    for idx, camera in enumerate(cameras):
        view_data = feature_field_views.get(camera.image_name)
        if view_data is None or view_data.feature_dim == 0:
            continue
        view_entries.append((idx, camera, view_data))

    if not view_entries:
        raise ValueError("No matching feature-field views were found for the provided cameras.")

    # Order views by image name (capture order for video/COLMAP sequences). Training
    # cameras arrive shuffled, which would make `matching_max_view_gap` select random
    # view pairs instead of temporal neighbours.
    view_entries.sort(key=lambda entry: entry[1].image_name)

    feature_dim = view_entries[0][2].feature_dim
    mask_geometry_signatures = None
    if use_geometry_matching:
        mask_geometry_signatures = build_mask_geometry_signatures(
            gaussians_xyz,
            view_entries,
            max_sample_points=matching_geometry_sample_points,
            max_points_per_mask=matching_geometry_max_points_per_mask,
            use_zbuffer_visibility=use_zbuffer_visibility,
            zbuffer_abs_tolerance=zbuffer_abs_tolerance,
            zbuffer_rel_tolerance=zbuffer_rel_tolerance,
        )

    # Collect all mask features from all views
    all_mask_descriptors = []  # List of (view_idx, local_mask_id, feature_vector)
    for view_idx, (cam_idx, camera, view_data) in enumerate(view_entries):
        tensors = view_data.to_device('cpu')
        mask_features = tensors["features"]  # (num_masks, feature_dim)
        for local_mask_id in range(mask_features.shape[0]):
            all_mask_descriptors.append({
                'view_idx': view_idx,
                'cam_idx': cam_idx,
                'local_mask_id': local_mask_id,
                'feature': mask_features[local_mask_id].cpu()
            })

    similarity_threshold = matching_threshold
    same_view_threshold = same_view_matching_threshold

    if use_improved_matching:
        # Step 1: Build matching graph with Union-Find
        local_to_global_map, global_mask_id = build_cross_view_matching_graph(
            all_mask_descriptors,
            similarity_threshold=similarity_threshold,
            same_view_threshold=same_view_threshold,
            max_view_gap=matching_max_view_gap,
            topk_per_mask=matching_topk_per_mask,
            one_to_one_per_view_pair=matching_one_to_one,
            mask_geometry_signatures=mask_geometry_signatures,
            geometry_weight=matching_geometry_weight,
            geometry_threshold=matching_geometry_threshold,
            geometry_semantic_floor=matching_geometry_semantic_floor,
            prevent_view_conflicts=prevent_view_conflicts,
        )

        if use_multiview_refinement:
            local_to_global_map, global_mask_id = refine_matching_with_multiview_consensus(
                local_to_global_map,
                all_mask_descriptors,
                view_entries,
                min_consensus_views=min_consensus_views
            )
        else:
            print("Skip multi-view refinement")
    else:
        # Original greedy matching (fallback)
        local_to_global_map = {}  # (view_idx, local_mask_id) -> global_mask_id
        global_mask_id = 0
        assigned = set()

        for i, desc_i in enumerate(all_mask_descriptors):
            key_i = (desc_i['view_idx'], desc_i['local_mask_id'])
            if key_i in assigned:
                continue

            # Start new cluster
            cluster_members = [key_i]
            assigned.add(key_i)

            # Find all similar masks (including from SAME view for part merging)
            feat_i = desc_i['feature']
            for j, desc_j in enumerate(all_mask_descriptors):
                if i == j:
                    continue
                key_j = (desc_j['view_idx'], desc_j['local_mask_id'])
                if key_j in assigned:
                    continue

                # Compute cosine similarity
                feat_j = desc_j['feature']
                similarity = torch.nn.functional.cosine_similarity(
                    feat_i.unsqueeze(0), feat_j.unsqueeze(0)
                ).item()

                same_view = (desc_i['view_idx'] == desc_j['view_idx'])
                if same_view and same_view_threshold is None:
                    continue
                threshold = same_view_threshold if same_view else similarity_threshold

                if similarity > threshold:
                    cluster_members.append(key_j)
                    assigned.add(key_j)

            # Assign global ID to all members of this cluster
            for member_key in cluster_members:
                local_to_global_map[member_key] = global_mask_id

            global_mask_id += 1

    global_mask_count = int(global_mask_id)

    accumulated_features = torch.zeros(N, feature_dim, device=device)
    accumulated_weights = torch.zeros(N, 1, device=device)
    view_count = torch.zeros(N, device=device)

    vote_accumulator = SparseVoteAccumulator(num_ids=max(1, global_mask_count), device=device)

    for local_idx, (cam_idx, camera, view_data) in enumerate(view_entries):
        tensors_on_device = view_data.to_device(device)
        mask_indices = tensors_on_device["mask_indices"].long()
        mask_features = tensors_on_device["features"]
        mask_areas = tensors_on_device.get("areas", None)

        num_local_masks = int(mask_features.shape[0])
        if num_local_masks == 0:
            continue

        # (local mask id) -> (global mask id) lookup table for this view; -1 = unmapped.
        local_to_global_lut = torch.full((num_local_masks,), -1, dtype=torch.long, device=device)
        for local_mask_id in range(num_local_masks):
            local_to_global_lut[local_mask_id] = int(local_to_global_map.get((local_idx, local_mask_id), -1))

        batch_size = 30000
        num_batches = (N + batch_size - 1) // batch_size
        depth_buffer = None
        if use_zbuffer_visibility:
            depth_buffer = build_projection_depth_buffer(
                gaussians_xyz,
                camera,
                view_data.width,
                view_data.height,
                batch_size=batch_size,
            )

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, N)
            batch_xyz = gaussians_xyz[start_idx:end_idx]

            points_2d_batch, depths_batch, valid_mask_batch = project_points_to_camera(batch_xyz, camera)
            valid_mask_batch = apply_zbuffer_visibility(
                points_2d_batch,
                depths_batch,
                valid_mask_batch,
                depth_buffer,
                view_data.width,
                view_data.height,
                abs_tolerance=zbuffer_abs_tolerance,
                rel_tolerance=zbuffer_rel_tolerance,
            )

            sampled_features_batch, has_region, region_ids_batch = _sample_mask_region_features(
                points_2d_batch, mask_indices, mask_features, view_data.width, view_data.height
            )
            valid_mask_batch = valid_mask_batch & has_region

            valid_batch_indices = torch.where(valid_mask_batch)[0]
            if valid_batch_indices.numel() == 0:
                continue

            valid_region_ids = region_ids_batch[valid_batch_indices].long()
            area_vote_weights = compute_area_vote_weights(
                mask_areas,
                valid_region_ids,
                area_alpha=float(mask_vote_area_alpha),
                max_weight=float(mask_vote_max_weight),
            )
            mapped_global_ids = local_to_global_lut[valid_region_ids]
            mapped = mapped_global_ids >= 0
            vote_accumulator.add(
                valid_batch_indices[mapped] + start_idx,
                mapped_global_ids[mapped],
                area_vote_weights.to(device)[mapped],
            )

            weights_batch = compute_mask_lifting_weights(batch_xyz, camera, depths_batch, valid_mask_batch)
            accumulated_features[start_idx:end_idx] += sampled_features_batch * weights_batch.unsqueeze(1)
            accumulated_weights[start_idx:end_idx] += weights_batch.unsqueeze(1)
            view_count[start_idx:end_idx] += valid_mask_batch.float()

            del points_2d_batch, depths_batch, valid_mask_batch, sampled_features_batch, has_region, weights_batch

        del depth_buffer
        _clear_view_device_cache(view_data, device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    view_count = view_count.cpu()
    gaussian_features = accumulated_features / (accumulated_weights + 1e-6)
    gaussian_mask_ids, rejected_by_confidence = resolve_mask_id_votes(
        vote_accumulator,
        num_points=N,
        min_count=int(mask_vote_min_count),
        min_score_ratio=float(mask_vote_min_score_ratio),
        min_margin=float(mask_vote_min_margin),
    )
    gaussian_mask_ids = gaussian_mask_ids.cpu()

    voted_mask_ids = gaussian_mask_ids.clone()
    num_voted = (voted_mask_ids >= 0).sum().item()
    num_voted_unique = len(torch.unique(voted_mask_ids[voted_mask_ids >= 0]))
    voted_id_counts = {}
    if num_voted_unique > 0:
        voted_ids, voted_counts = torch.unique(voted_mask_ids[voted_mask_ids >= 0], return_counts=True)
        top_order = torch.argsort(voted_counts, descending=True)[:20]
        top_summary = []
        for idx in top_order:
            mask_id = int(voted_ids[idx].item())
            count = int(voted_counts[idx].item())
            voted_id_counts[str(mask_id)] = count
            top_summary.append((mask_id, count))
        for mask_id, count in zip(voted_ids.cpu().numpy().tolist(), voted_counts.cpu().numpy().tolist()):
            voted_id_counts[str(int(mask_id))] = int(count)

    variance_sum = torch.zeros(N)

    for local_idx, (cam_idx, camera, view_data) in enumerate(view_entries):
        tensors_on_device = view_data.to_device(device)
        mask_indices = tensors_on_device["mask_indices"].long()
        mask_features = tensors_on_device["features"]

        if mask_features.shape[0] == 0:
            continue

        batch_size = 30000
        num_batches = (N + batch_size - 1) // batch_size
        depth_buffer = None
        if use_zbuffer_visibility:
            depth_buffer = build_projection_depth_buffer(
                gaussians_xyz,
                camera,
                view_data.width,
                view_data.height,
                batch_size=batch_size,
            )

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, N)
            batch_xyz = gaussians_xyz[start_idx:end_idx]

            points_2d_batch, depths_batch, valid_mask_batch = project_points_to_camera(batch_xyz, camera)
            valid_mask_batch = apply_zbuffer_visibility(
                points_2d_batch,
                depths_batch,
                valid_mask_batch,
                depth_buffer,
                view_data.width,
                view_data.height,
                abs_tolerance=zbuffer_abs_tolerance,
                rel_tolerance=zbuffer_rel_tolerance,
            )
            sampled_features_batch, has_region, _ = _sample_mask_region_features(
                points_2d_batch, mask_indices, mask_features, view_data.width, view_data.height
            )
            valid_mask_batch = valid_mask_batch & has_region

            residual_batch = ((sampled_features_batch - gaussian_features[start_idx:end_idx]) ** 2).mean(dim=1)
            variance_sum[start_idx:end_idx] += (residual_batch * valid_mask_batch.float()).detach().cpu()

            del points_2d_batch, depths_batch, valid_mask_batch, sampled_features_batch, has_region, residual_batch
            torch.cuda.empty_cache()

        del depth_buffer
        _clear_view_device_cache(view_data, device)

    feature_variance = variance_sum / (view_count + 1e-6)
    feature_variance[view_count < min_views] = float("inf")

    reliable_mask = (feature_variance < variance_threshold) & (view_count >= min_views)
    feature_variance_clamped = torch.clamp(feature_variance, min=0.0)
    reliability_weights = torch.exp(-variance_alpha * feature_variance_clamped)
    reliability_weights[~reliable_mask] = 0.0
    reliability_weights = torch.clamp(reliability_weights, 0.0, 1.0)

    if filter_mask_ids_by_reliability:
        gaussian_mask_ids[~reliable_mask] = -1
    else:
        # Keep geometric/mask identity voting independent from feature supervision reliability.
        # Reliability still controls semantic feature losses, but low feature confidence should
        # not erase IDs that are needed for qualitative object visualization/editing.
        gaussian_mask_ids = voted_mask_ids
        gaussian_mask_ids[view_count < min_views] = -1

    feature_variance = feature_variance.to(device)
    reliability_weights = reliability_weights.to(device)
    reliable_mask = reliable_mask.to(device)

    finite_variance = feature_variance[torch.isfinite(feature_variance)]
    mean_variance = finite_variance.mean().item() if finite_variance.numel() > 0 else float("inf")

    stats = {
        "total_points": N,
        "reliable_points": reliable_mask.sum().item(),
        "reliability_ratio": (reliable_mask.sum() / N).item(),
        "mean_variance": mean_variance,
        "mean_view_count": view_count.float().mean().item(),
        "mean_weight": reliability_weights.mean().item(),
        "voted_mask_points": num_voted,
        "voted_unique_masks": num_voted_unique,
        "mask_ids_filter_by_reliability": filter_mask_ids_by_reliability,
        "view_image_names": [camera.image_name for _, camera, _ in view_entries],
        "local_to_global_map": [
            {
                "view_idx": int(view_idx),
                "local_mask_id": int(local_mask_id),
                "global_mask_id": int(global_id),
            }
            for (view_idx, local_mask_id), global_id in sorted(local_to_global_map.items())
        ],
        "global_mask_count": int(global_mask_count),
        "matching_threshold": float(matching_threshold),
        "same_view_matching_threshold": (
            None if same_view_matching_threshold is None else float(same_view_matching_threshold)
        ),
        "matching_max_view_gap": (
            None if matching_max_view_gap is None else int(matching_max_view_gap)
        ),
        "matching_topk_per_mask": (
            None if matching_topk_per_mask is None else int(matching_topk_per_mask)
        ),
        "matching_one_to_one": bool(matching_one_to_one),
        "use_geometry_matching": bool(use_geometry_matching),
        "matching_geometry_sample_points": int(matching_geometry_sample_points),
        "matching_geometry_max_points_per_mask": int(matching_geometry_max_points_per_mask),
        "matching_geometry_weight": float(matching_geometry_weight),
        "matching_geometry_threshold": float(matching_geometry_threshold),
        "matching_geometry_semantic_floor": float(matching_geometry_semantic_floor),
        "prevent_view_conflicts": bool(prevent_view_conflicts),
        "use_zbuffer_visibility": bool(use_zbuffer_visibility),
        "zbuffer_abs_tolerance": float(zbuffer_abs_tolerance),
        "zbuffer_rel_tolerance": float(zbuffer_rel_tolerance),
        "geometry_signature_masks": (
            0 if mask_geometry_signatures is None else int(len(mask_geometry_signatures))
        ),
        "mask_vote_area_alpha": float(mask_vote_area_alpha),
        "mask_vote_max_weight": float(mask_vote_max_weight),
        "mask_vote_min_count": int(mask_vote_min_count),
        "mask_vote_min_score_ratio": float(mask_vote_min_score_ratio),
        "mask_vote_min_margin": float(mask_vote_min_margin),
        "voted_id_counts": voted_id_counts,
    }
    return gaussian_features, reliability_weights, stats, gaussian_mask_ids
