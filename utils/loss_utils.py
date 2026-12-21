# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

import os

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp


def chunked_knn_indices(query, reference, k, chunk_size=None):
    """Return exact k-NN indices without materializing the full distance matrix."""
    if chunk_size is None:
        chunk_size = int(os.getenv("KNN_QUERY_CHUNK_SIZE", "64"))
    if chunk_size <= 0:
        raise ValueError("KNN_QUERY_CHUNK_SIZE must be greater than zero")

    index_chunks = []
    with torch.no_grad():
        for start in range(0, query.shape[0], chunk_size):
            distances = torch.cdist(query[start:start + chunk_size], reference)
            _, indices = distances.topk(k, largest=False, dim=1)
            index_chunks.append(indices)
            del distances

    return torch.cat(index_chunks, dim=0)


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def loss_cls_3d(features, predictions, k=5, lambda_val=2.0, max_points=200000, sample_size=800):
    """
    Compute the neighborhood consistency loss for a 3D point cloud using Top-k neighbors
    and the KL divergence.
    """
    # Conditionally downsample if points exceed max_points
    if features.size(0) > max_points:
        indices = torch.randperm(features.size(0))[:max_points]
        features = features[indices]
        predictions = predictions[indices]

    # Randomly sample points
    indices = torch.randperm(features.size(0))[:sample_size]
    sample_features = features[indices]
    sample_preds = predictions[indices]

    # Compute the same exact top-k neighbors in bounded-memory query chunks.
    neighbor_indices_tensor = chunked_knn_indices(sample_features, features, k)

    # Fetch neighbor predictions using indexing
    neighbor_preds = predictions[neighbor_indices_tensor]

    # Compute KL divergence
    kl = sample_preds.unsqueeze(1) * (torch.log(sample_preds.unsqueeze(1) + 1e-10) - torch.log(neighbor_preds + 1e-10))
    loss = kl.sum(dim=-1).mean()

    # Normalize loss into [0, 1]
    num_classes = predictions.size(1)
    normalized_loss = loss / num_classes

    return lambda_val * normalized_loss

def semantic_feature_supervision_loss(
    predicted_features,
    target_features,
    reliability_weights=None,
    lambda_val=1.0,
):
    """
    Direct lifted-feature supervision from Eq. (7).
    """
    if target_features is None or target_features.numel() == 0:
        return torch.tensor(0.0, device=predicted_features.device)

    chunk_size = int(os.getenv("SEMANTIC_TARGET_CHUNK_SIZE", "16384"))
    if chunk_size <= 0:
        raise ValueError("SEMANTIC_TARGET_CHUNK_SIZE must be greater than zero")

    if reliability_weights is not None and reliability_weights.numel() > 0:
        weights = reliability_weights.detach().to(predicted_features.device).float()
        valid_mask = weights > 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=predicted_features.device)
        denominator = weights[valid_mask].sum() + 1e-6
    else:
        weights = None
        valid_mask = None
        denominator = predicted_features.shape[0]

    numerator = predicted_features.new_zeros(())
    target_features = target_features.detach()
    for start in range(0, predicted_features.shape[0], chunk_size):
        end = min(start + chunk_size, predicted_features.shape[0])
        target_chunk = target_features[start:end].to(predicted_features.device)
        per_point_loss = ((predicted_features[start:end] - target_chunk) ** 2).mean(dim=1)
        if weights is not None:
            chunk_mask = valid_mask[start:end]
            chunk_loss = (
                per_point_loss[chunk_mask] * weights[start:end][chunk_mask]
            ).sum()
        else:
            chunk_loss = per_point_loss.sum()
        numerator = numerator + chunk_loss

    loss = numerator / denominator

    return lambda_val * loss


def knn_semantic_regularization_loss(
    gaussians_xyz,
    semantic_features,
    k=5,
    lambda_val=1.0,
    max_points=100000,
    sample_size=2048,
    reliability_weights=None,
):
    """
    5-NN semantic smoothness regularizer from Eq. (8).
    """
    device = semantic_features.device
    num_points = gaussians_xyz.shape[0]

    if num_points == 0:
        return torch.tensor(0.0, device=device)

    xyz = gaussians_xyz
    features = semantic_features
    weights = reliability_weights.detach().to(device) if reliability_weights is not None and reliability_weights.numel() > 0 else None

    if weights is not None:
        valid_indices = torch.where(weights > 0)[0]
        if valid_indices.numel() == 0:
            return torch.tensor(0.0, device=device)
        xyz = xyz[valid_indices]
        features = features[valid_indices]
        weights = weights[valid_indices]

    if xyz.shape[0] > max_points:
        keep = torch.randperm(xyz.shape[0], device=device)[:max_points]
        xyz = xyz[keep]
        features = features[keep]
        if weights is not None:
            weights = weights[keep]

    if xyz.shape[0] <= 1:
        return torch.tensor(0.0, device=device)

    sample_size = min(sample_size, xyz.shape[0])
    sample_indices = torch.randperm(xyz.shape[0], device=device)[:sample_size]
    sample_xyz = xyz[sample_indices]
    sample_features = features[sample_indices]
    sample_weights = weights[sample_indices] if weights is not None else None

    knn = min(k + 1, xyz.shape[0])
    neighbor_indices = chunked_knn_indices(sample_xyz, xyz, knn)
    neighbor_indices = neighbor_indices[:, 1:] if knn > 1 else neighbor_indices[:, :0]

    if neighbor_indices.numel() == 0:
        return torch.tensor(0.0, device=device)

    neighbor_features = features[neighbor_indices]
    residual = ((sample_features.unsqueeze(1) - neighbor_features) ** 2).mean(dim=2)

    if sample_weights is not None:
        neighbor_weights = weights[neighbor_indices]
        pair_weights = sample_weights.unsqueeze(1) * neighbor_weights
        valid_mask = pair_weights > 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=device)
        loss = (residual[valid_mask] * pair_weights[valid_mask]).sum() / (pair_weights[valid_mask].sum() + 1e-6)
    else:
        loss = residual.mean()

    return lambda_val * loss


# ----------------------------------------------------------------------------- geometry regularizers
def plane_normal_consistency_loss(
    gaussians_xyz: torch.Tensor,
    predicted_ids: torch.Tensor,
    k: int = 12,
    max_samples: int = 2000,
    lambda_val: float = 1.0
) -> torch.Tensor:
    
    if gaussians_xyz.numel() == 0:
        return torch.tensor(0.0, device=gaussians_xyz.device)

    device = gaussians_xyz.device
    N = gaussians_xyz.shape[0]
    max_samples = min(max_samples, N)

    sample_idx = torch.randperm(N, device=device)[:max_samples]
    sample_pts = gaussians_xyz[sample_idx]
    sample_ids = predicted_ids[sample_idx]

    nn_idx = chunked_knn_indices(sample_pts, gaussians_xyz, k + 1)[:, 1:]

    neighbors = gaussians_xyz[nn_idx]
    centered = neighbors - sample_pts.unsqueeze(1)

    cov = torch.matmul(centered.transpose(1, 2), centered) / k
    eigvals, eigvecs = torch.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    offsets = torch.abs(torch.sum(centered * normals.unsqueeze(1), dim=2))
    neighbor_ids = predicted_ids[nn_idx]
    same_mask = neighbor_ids == sample_ids.unsqueeze(1)

    if same_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    loss = offsets[same_mask].mean()
    return lambda_val * loss


def laplacian_smoothness_loss(
    gaussians_xyz: torch.Tensor,
    predicted_ids: torch.Tensor,
    k: int = 12,
    max_samples: int = 2000,
    lambda_val: float = 1.0
) -> torch.Tensor:
    if gaussians_xyz.numel() == 0:
        return torch.tensor(0.0, device=gaussians_xyz.device)

    device = gaussians_xyz.device
    N = gaussians_xyz.shape[0]
    max_samples = min(max_samples, N)

    sample_idx = torch.randperm(N, device=device)[:max_samples]
    sample_pts = gaussians_xyz[sample_idx]
    sample_ids = predicted_ids[sample_idx]

    nn_idx = chunked_knn_indices(sample_pts, gaussians_xyz, k + 1)[:, 1:]

    neighbors = gaussians_xyz[nn_idx]
    neighbor_ids = predicted_ids[nn_idx]
    same_mask = neighbor_ids == sample_ids.unsqueeze(1)

    same_counts = same_mask.sum(dim=1, keepdim=True).float()
    valid_mask = same_counts.squeeze(1) > 0
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    same_counts = torch.clamp(same_counts, min=1.0)
    barycenter = torch.sum(neighbors * same_mask.unsqueeze(2), dim=1) / same_counts
    deltas = torch.norm(sample_pts - barycenter, dim=1)
    loss = deltas[valid_mask].mean()
    return lambda_val * loss


def opacity_binarization_loss(
    opacity: torch.Tensor,
    lambda_val: float = 1.0
) -> torch.Tensor:
    if opacity.numel() == 0:
        return torch.tensor(0.0, device=opacity.device)

    opacity = torch.clamp(opacity, 1e-4, 1.0 - 1e-4)
    binary_term = (opacity * (1.0 - opacity)).mean()
    return lambda_val * binary_term


