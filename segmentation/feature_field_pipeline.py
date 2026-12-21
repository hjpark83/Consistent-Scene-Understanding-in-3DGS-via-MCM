from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 may be absent in minimal setups
    cv2 = None

from utils.dino_utils import DINOv2FeatureExtractor

from .edge_utils import LoGEdgeDetector
from .sam_refiner import SAMMaskGenerator
from .dino_cache import load_feature_from_cache, save_feature_to_cache


@dataclass
class FeatureFieldConfig:
    sam_checkpoint: str
    
    # DEFAULT ARGUMENTS
    sam_model_type: str = "vit_h"
    device: str = "cuda"
    sam_device: Optional[str] = None
    sam_fallback_device: str = "cpu"
    dino_model_name: str = "dinov2_vits14"
    dino_fallback_models: Optional[List[str]] = None
    min_mask_area: int = 512

    # LoG EDGE DETECTION PARAMETERS 
    log_sigma: float = 2.0
    laplacian_ksize: int = 3
    
    # MCM HYPERPARAMETERS
    feature_weight: float = 0.5                 # w_sem
    feature_sim_threshold: float = 0.0          
    edge_strength_threshold: float = 1.0       
    edge_penalty: float = 0.2                   # w_edge
    merge_score_threshold: float = 0.80         # tau_merge in Eq. (1)
    normalize_merge_score: bool = True          # Keep tau_merge scale in [0, 1]
    boundary_reduction: str = "mean"           
    boundary_percentile: float = 90.0

    adjacency_dilation: int = 2               
    min_contact_ratio: float = 0.01           
    max_merge_iterations: int = 1000
    adjacency_max_bbox_gap: int = 4         
    feature_margin: float = 0.0                 
    enable_containment_merge: bool = True       
    containment_ratio_threshold: float = 0.85
    containment_feature_threshold: float = 0.55

    # Pixels no SAM mask covers (segmentation/mask_fill.py): gaps join the nearest mask, larger uncovered
    # regions become residual masks that join one adjacent, larger region after MCM if S(i, j) > tau.
    fill_unassigned: bool = False
    fill_min_region_fraction: float = 0.001
    fill_sam_prompts: bool = True               # split large uncovered regions with SAM point prompts

    # SAM kwargs for finer initial segmentation
    sam_generator_kwargs: Optional[Dict[str, float]] = field(default_factory=lambda: {
        "points_per_side": 32,                  # More points = finer segmentation
        "pred_iou_thresh": 0.88,                # Higher = better quality masks
        "stability_score_thresh": 0.95,         # Higher = more stable masks
        "min_mask_region_area": 400,            # Lower = keep smaller regions
    })
    
    dino_max_long_edge: int = 1600
    dino_tile_size: int = 0
    dino_tile_stride: Optional[int] = None
    dino_cache_dir: Optional[str] = None
    dino_cache_precision: str = "float32"
    sam_max_long_edge: int = 2048
    
    # DEPTH-AWARE MERGING PARAMETERS
    use_depth: bool = True
    depth_method: str = "depth_anything_v2"
    depth_cache_dir: Optional[str] = None
    depth_diff_threshold: float = 0.20          # tau_depth
    depth_boundary_threshold: float = 1.0      
    depth_weight: float = 0.2                   # w_depth
    depth_boundary_weight: float = 0.1          # w_dbound
    depth_affinity_sigma2: float = 0.05         # sigma_d^2 in Eq. (1)
    depth_gradient_sigma: float = 1.0           # Smaller sigma = sharper depth boundaries

@dataclass
class MaskRegion:
    mask: np.ndarray
    feature: torch.Tensor
    area: int
    bbox: Tuple[int, int, int, int]
    region_id: int
    source_ids: List[int] = field(default_factory=list)
    mean_depth: float = 0.0


def _compute_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0, 0, 0
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())
    return x_min, y_min, x_max, y_max


def _binary_dilate_once(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    result = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy : dy + h, dx : dx + w]
    return result


def binary_dilation(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    result = mask.copy()
    for _ in range(iterations):
        result = _binary_dilate_once(result)
    return result


def _bbox_window(bbox: Tuple[int, int, int, int], pad: int = 0, shape: Optional[Tuple[int, int]] = None):
    """(y0, y1, x0, x1) half-open window of an inclusive (x_min, y_min, x_max, y_max) bbox."""
    x_min, y_min, x_max, y_max = bbox
    y0, y1, x0, x1 = y_min - pad, y_max + 1 + pad, x_min - pad, x_max + 1 + pad
    if shape is not None:
        y0, x0 = max(0, y0), max(0, x0)
        y1, x1 = min(shape[0], y1), min(shape[1], x1)
    return y0, y1, x0, x1


def _intersect_windows(a, b):
    y0, y1 = max(a[0], b[0]), min(a[1], b[1])
    x0, x1 = max(a[2], b[2]), min(a[3], b[3])
    if y0 >= y1 or x0 >= x1:
        return None
    return y0, y1, x0, x1


def _extract(array: np.ndarray, array_window, window) -> np.ndarray:
    """Sub-array of a cropped mask over `window`; pixels outside the crop are False."""
    y0, y1, x0, x1 = window
    out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    inter = _intersect_windows(array_window, window)
    if inter is None:
        return out
    iy0, iy1, ix0, ix1 = inter
    ay0, _, ax0, _ = array_window
    out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = array[iy0 - ay0 : iy1 - ay0, ix0 - ax0 : ix1 - ax0]
    return out


@dataclass
class _RegionGeometry:
    """Bbox-cropped morphology of a region (identical to full-image dilation)."""

    dilated: np.ndarray
    dilated_window: Tuple[int, int, int, int]
    ring: np.ndarray  # dilate(mask, 1) XOR mask
    ring_window: Tuple[int, int, int, int]

    @classmethod
    def build(cls, mask: np.ndarray, bbox, dilation: int) -> "_RegionGeometry":
        shape = mask.shape
        dil_window = _bbox_window(bbox, pad=dilation, shape=shape)
        y0, y1, x0, x1 = dil_window
        dilated = binary_dilation(mask[y0:y1, x0:x1], iterations=dilation)
        ring_window = _bbox_window(bbox, pad=1, shape=shape)
        ry0, ry1, rx0, rx1 = ring_window
        crop = mask[ry0:ry1, rx0:rx1]
        ring = np.logical_xor(binary_dilation(crop, iterations=1), crop)
        return cls(dilated=dilated, dilated_window=dil_window, ring=ring, ring_window=ring_window)


class MaskFeatureLifter:
    def __init__(
        self,
        extractor: DINOv2FeatureExtractor,
        max_long_edge: int,
        tile_size: int,
        tile_stride: Optional[int],
    ):
        self.extractor = extractor
        self.max_long_edge = max_long_edge
        self.tile_size = max(0, tile_size)
        self.tile_stride = tile_stride if tile_stride is not None else tile_size
        self.patch_size = getattr(extractor, "patch_size", 14)

    def compute_feature_map(self, image: np.ndarray) -> torch.Tensor:
        processed = self._maybe_downscale(image)
        padded, pad_h, pad_w = self._pad_to_patch_multiple(processed)

        with torch.no_grad():
            if self.tile_size > 0 and (
                padded.shape[0] > self.tile_size or padded.shape[1] > self.tile_size
            ):
                features = self._extract_features_tiled(padded)
            else:
                features = self.extractor.extract_features(padded)

        features = self._remove_feature_padding(features, pad_h, pad_w)
        result = features.detach().cpu()

        # Clear GPU memory
        del features
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return result

    def build_regions(self, masks: Sequence[np.ndarray], feature_map: torch.Tensor, depth_map: Optional[np.ndarray] = None) -> List[MaskRegion]:
        if not masks:
            return []

        target_shape = masks[0].shape
        if depth_map is not None and depth_map.shape != target_shape:
            depth_img = Image.fromarray(np.asarray(depth_map, dtype=np.float32))
            depth_map = np.asarray(
                depth_img.resize((target_shape[1], target_shape[0]), Image.BILINEAR),
                dtype=np.float32,
            )
        upsampled = self._upsample_feature_map(feature_map, target_shape)
        regions: List[MaskRegion] = []

        for idx, mask in enumerate(masks):
            area = int(mask.sum())
            if area == 0:
                continue
            mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(-1)
            pooled = (upsampled * mask_tensor).sum(dim=(0, 1)) / (area + 1e-6)

            # Compute mean depth for this region
            mean_depth = 0.0
            if depth_map is not None:
                mean_depth = float(depth_map[mask].mean())

            regions.append(
                MaskRegion(
                    mask=mask,
                    feature=pooled,
                    area=area,
                    bbox=_compute_bbox(mask),
                    region_id=idx,
                    source_ids=[idx],
                    mean_depth=mean_depth,
                )
            )
        return regions

    def _maybe_downscale(self, image: np.ndarray) -> np.ndarray:
        if self.max_long_edge <= 0:
            return image
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest <= self.max_long_edge:
            return image
        scale = self.max_long_edge / float(longest)
        new_size = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        resized = Image.fromarray(image).resize(new_size, Image.BICUBIC)
        return np.array(resized)

    def _pad_to_patch_multiple(self, image: np.ndarray) -> Tuple[np.ndarray, int, int]:
        height, width = image.shape[:2]
        pad_h = (math.ceil(height / self.patch_size) * self.patch_size) - height
        pad_w = (math.ceil(width / self.patch_size) * self.patch_size) - width
        if pad_h == 0 and pad_w == 0:
            return image, 0, 0
        padded = np.pad(
            image,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="edge",
        )
        return padded, pad_h, pad_w

    def _remove_feature_padding(self, feature_map: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
        if pad_h == 0 and pad_w == 0:
            return feature_map
        pad_tokens_h = pad_h // self.patch_size
        pad_tokens_w = pad_w // self.patch_size
        h, w, _ = feature_map.shape
        end_h = h - pad_tokens_h if pad_tokens_h > 0 else h
        end_w = w - pad_tokens_w if pad_tokens_w > 0 else w
        return feature_map[:end_h, :end_w]

    def _extract_features_tiled(self, image: np.ndarray) -> torch.Tensor:
        tile_size = max(self.patch_size, (self.tile_size // self.patch_size) * self.patch_size)
        stride = self.tile_stride or tile_size
        stride = max(self.patch_size, (stride // self.patch_size) * self.patch_size)

        height, width = image.shape[:2]
        tile_size = min(tile_size, height, width)

        h_tokens = height // self.patch_size
        w_tokens = width // self.patch_size
        feature_dim = self.extractor.feature_dim

        feature_sum = torch.zeros(h_tokens, w_tokens, feature_dim, dtype=torch.float32)
        counts = torch.zeros(h_tokens, w_tokens, dtype=torch.float32)

        y_positions = self._generate_positions(height, tile_size, stride)
        x_positions = self._generate_positions(width, tile_size, stride)

        for y0 in y_positions:
            for x0 in x_positions:
                y1 = y0 + tile_size
                x1 = x0 + tile_size
                tile = image[y0:y1, x0:x1]
                tile_features = self.extractor.extract_features(tile).detach().cpu()
                th, tw, _ = tile_features.shape

                y_patch0 = y0 // self.patch_size
                x_patch0 = x0 // self.patch_size

                feature_sum[y_patch0 : y_patch0 + th, x_patch0 : x_patch0 + tw] += tile_features
                counts[y_patch0 : y_patch0 + th, x_patch0 : x_patch0 + tw] += 1.0

                # Clear memory after each tile
                del tile_features
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        counts = torch.clamp(counts, min=1.0).unsqueeze(-1)
        return feature_sum / counts

    @staticmethod
    def _generate_positions(length: int, tile: int, stride: int) -> List[int]:
        positions = list(range(0, max(1, length - tile + 1), stride))
        if positions[-1] != length - tile:
            positions.append(max(0, length - tile))
        return sorted(set(positions))

    @staticmethod
    def _upsample_feature_map(feature_map: torch.Tensor, target_shape: Tuple[int, int]) -> torch.Tensor:
        tensor = feature_map.permute(2, 0, 1).unsqueeze(0)  # (1, D, Hf, Wf)
        upsampled = F.interpolate(tensor, size=target_shape, mode="bilinear", align_corners=False)
        return upsampled.squeeze(0).permute(1, 2, 0)  # (H, W, D)


class HierarchicalMaskMerger:
    def __init__(
        self,
        feature_sim_threshold: float,
        edge_strength_threshold: float,
        edge_penalty: float,
        merge_score_threshold: float,
        adjacency_dilation: int,
        min_contact_ratio: float,
        max_merge_iterations: int,
        depth_diff_threshold: Optional[float] = None,
        depth_boundary_threshold: Optional[float] = None,
        depth_weight: float = 0.0,
        depth_affinity_sigma2: float = 0.05,
        max_bbox_gap: int = 4,
        feature_margin: float = 0.1,
        depth_boundary_weight: float = 0.0,
        feature_weight: float = 1.0,
        normalize_merge_score: bool = True,
        boundary_reduction: str = "mean",
        boundary_percentile: float = 90.0,
        enable_containment_merge: bool = True,
        containment_ratio_threshold: float = 0.85,
        containment_feature_threshold: float = 0.60,
    ) -> None:
        self.feature_sim_threshold = feature_sim_threshold
        self.edge_strength_threshold = edge_strength_threshold
        self.edge_penalty = edge_penalty
        self.edge_weight = edge_penalty  # Alias for clarity in scoring
        self.feature_weight = feature_weight
        self.merge_score_threshold = merge_score_threshold
        self.adjacency_dilation = adjacency_dilation
        self.min_contact_ratio = min_contact_ratio
        self.max_merge_iterations = max_merge_iterations
        self.max_bbox_gap = max(0, max_bbox_gap)
        self.feature_margin = feature_margin
        # Depth-aware parameters
        self.depth_diff_threshold = depth_diff_threshold
        self.depth_boundary_threshold = depth_boundary_threshold
        self.depth_weight = depth_weight
        self.depth_affinity_sigma2 = max(float(depth_affinity_sigma2), 1e-8)
        self.depth_boundary_weight = depth_boundary_weight
        self.use_depth = depth_diff_threshold is not None
        self.normalize_merge_score = normalize_merge_score
        self.boundary_reduction = boundary_reduction
        self.boundary_percentile = float(boundary_percentile)
        self.enable_containment_merge = enable_containment_merge
        self.containment_ratio_threshold = float(containment_ratio_threshold)
        self.containment_feature_threshold = float(containment_feature_threshold)

    def merge(
        self,
        regions: List[MaskRegion],
        edge_map: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        depth_gradients: Optional[np.ndarray] = None,
    ) -> List[MaskRegion]:
        """
        Greedy merging: each iteration merges the best containment pair if any,
        otherwise the best-scoring adjacent pair above tau_merge.

        A pair's score depends only on its two regions and the static cue maps,
        so per-region morphology (on bbox crops) and per-pair scores are cached
        and only pairs involving the newly merged region are evaluated. This is
        output-identical to re-scoring every pair each iteration.
        """
        merged_regions = list(regions)
        self._geometry_cache: Dict[int, _RegionGeometry] = {}
        self._pair_score_cache: Dict[Tuple[int, int], Optional[float]] = {}
        self._containment_cache: Dict[Tuple[int, int], Optional[float]] = {}
        self._next_uid = 0
        for region in merged_regions:
            self._assign_uid(region)

        iteration = 0
        while iteration < self.max_merge_iterations:
            candidate = None
            if self.enable_containment_merge:
                candidate = self._select_containment_pair(merged_regions, depth_map)
            if candidate is None:
                candidate = self._select_best_pair(merged_regions, edge_map, depth_map, depth_gradients)
            if candidate is None:
                break

            i, j = candidate
            new_region = self._merge_pair(merged_regions[i], merged_regions[j], depth_map)
            self._assign_uid(new_region)

            # Replace regions with merged result
            merged_regions.pop(max(i, j))
            merged_regions.pop(min(i, j))
            merged_regions.append(new_region)
            iteration += 1

        return merged_regions

    # ------------------------------------------------------------------
    # Caching helpers
    # ------------------------------------------------------------------
    def _assign_uid(self, region: MaskRegion) -> int:
        uid = self._next_uid
        self._next_uid += 1
        region._merge_uid = uid
        return uid

    def _uid(self, region: MaskRegion) -> int:
        uid = getattr(region, "_merge_uid", None)
        if uid is None:
            uid = self._assign_uid(region)
        return uid

    def _pair_key(self, a: MaskRegion, b: MaskRegion) -> Tuple[int, int]:
        ua, ub = self._uid(a), self._uid(b)
        return (ua, ub) if ua < ub else (ub, ua)

    def _geometry(self, region: MaskRegion) -> "_RegionGeometry":
        uid = self._uid(region)
        geom = self._geometry_cache.get(uid)
        if geom is None:
            geom = _RegionGeometry.build(region.mask, region.bbox, self.adjacency_dilation)
            self._geometry_cache[uid] = geom
        return geom

    def _cached_pair_score(self, a, b, edge_map, depth_map, depth_gradients) -> Optional[float]:
        key = self._pair_key(a, b)
        if key in self._pair_score_cache:
            return self._pair_score_cache[key]
        score = self._compute_pair_score(a, b, edge_map, depth_map, depth_gradients)
        self._pair_score_cache[key] = score
        return score

    def _compute_pair_score(self, a, b, edge_map, depth_map, depth_gradients) -> Optional[float]:
        """Composite merge score S(i, j) of Eq. (1), or None if the pair is not a candidate."""
        if self._bbox_gap(a.bbox, b.bbox) > self.max_bbox_gap:
            return None

        geom_a, geom_b = self._geometry(a), self._geometry(b)
        window = _intersect_windows(geom_a.dilated_window, geom_b.dilated_window)
        if window is None:
            return None
        contact_zone = _extract(geom_a.dilated, geom_a.dilated_window, window) & _extract(
            geom_b.dilated, geom_b.dilated_window, window
        )
        contact = int(contact_zone.sum())
        if contact <= 0:
            return None
        if contact / float(max(1, min(a.area, b.area))) < self.min_contact_ratio:
            return None

        feature_sim = self._feature_similarity(a, b)

        rings = _extract(geom_a.ring, geom_a.ring_window, window) | _extract(geom_b.ring, geom_b.ring_window, window)
        boundary = rings & contact_zone
        if not boundary.any():
            return None
        y0, y1, x0, x1 = window
        edge_strength = self._reduce_boundary_values(edge_map[y0:y1, x0:x1][boundary])

        depth_score = 0.0
        depth_boundary_penalty = 0.0
        if self.use_depth and depth_map is not None:
            if not self._check_depth_consistency(a, b, depth_map):
                return None
            depth_score = self._compute_depth_score(a, b, depth_map)
            if depth_gradients is not None and self.depth_boundary_weight > 0.0:
                depth_boundary_penalty = self._reduce_boundary_values(depth_gradients[y0:y1, x0:x1][boundary])

        positive_score = self.feature_weight * feature_sim + self.depth_weight * depth_score
        if self.normalize_merge_score:
            # Keep tau_merge on a [0, 1] scale. Without this normalization, the
            # max positive score is w_sem + w_depth = 0.7.
            positive_scale = max(self.feature_weight + self.depth_weight, 1e-6)
            positive_score = positive_score / positive_scale

        return positive_score - self.depth_boundary_weight * depth_boundary_penalty - self.edge_weight * edge_strength

    def _select_best_pair(
        self,
        regions: List[MaskRegion],
        edge_map: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        depth_gradients: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[int, int]]:
        best_pair: Optional[Tuple[int, int]] = None
        best_score = float("-inf")

        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                score = self._cached_pair_score(regions[i], regions[j], edge_map, depth_map, depth_gradients)
                if score is None:
                    continue
                if score > best_score:
                    best_score = score
                    best_pair = (i, j)

        if best_score <= self.merge_score_threshold:
            return None
        return best_pair

    def _select_containment_pair(
        self,
        regions: List[MaskRegion],
        depth_map: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[int, int]]:

        best_pair: Optional[Tuple[int, int]] = None
        best_score = float("-inf")

        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                key = self._pair_key(regions[i], regions[j])
                if key in self._containment_cache:
                    score = self._containment_cache[key]
                else:
                    score = self._compute_containment_score(regions[i], regions[j], depth_map)
                    self._containment_cache[key] = score
                if score is None:
                    continue
                if score > best_score:
                    best_score = score
                    best_pair = (i, j)

        return best_pair

    def _compute_containment_score(self, a: MaskRegion, b: MaskRegion, depth_map) -> Optional[float]:
        small, large = (a, b) if a.area <= b.area else (b, a)
        window = _intersect_windows(_bbox_window(small.bbox), _bbox_window(large.bbox))
        if window is None:
            return None
        y0, y1, x0, x1 = window
        overlap = int(np.logical_and(small.mask[y0:y1, x0:x1], large.mask[y0:y1, x0:x1]).sum())
        if overlap <= 0:
            return None

        containment = overlap / float(max(1, small.area))
        if containment < self.containment_ratio_threshold:
            return None

        feature_sim = self._feature_similarity(small, large)
        if feature_sim < self.containment_feature_threshold:
            return None

        if self.use_depth and depth_map is not None:
            if not self._check_depth_consistency(small, large, depth_map):
                return None

        # Prefer high containment, then semantic agreement.
        return 0.7 * containment + 0.3 * max(0.0, feature_sim)

    # ------------------------------------------------------------------
    # Uncached reference helpers (kept for clarity / external use)
    # ------------------------------------------------------------------
    @staticmethod
    def _feature_similarity(a: MaskRegion, b: MaskRegion) -> float:
        return torch.nn.functional.cosine_similarity(
            a.feature.unsqueeze(0), b.feature.unsqueeze(0), eps=1e-6
        ).item()

    def _reduce_boundary_values(self, values: np.ndarray) -> float:
        if values.size == 0:
            return 0.0
        mode = self.boundary_reduction.lower()
        if mode == "max":
            return float(values.max())
        if mode == "mean":
            return float(values.mean())
        if mode == "median":
            return float(np.median(values))
        if mode == "percentile":
            percentile = min(100.0, max(0.0, self.boundary_percentile))
            return float(np.percentile(values, percentile))
        raise ValueError(f"Unknown boundary reduction: {self.boundary_reduction}")

    def _merge_pair(self, a: MaskRegion, b: MaskRegion, depth_map: Optional[np.ndarray] = None) -> MaskRegion:
        merged_mask = np.logical_or(a.mask, b.mask)
        total_area = max(1, a.area + b.area)
        merged_feature = (a.feature * a.area + b.feature * b.area) / total_area
        merged_bbox = _compute_bbox(merged_mask)
        merged_ids = a.source_ids + b.source_ids

        # Compute mean depth for merged region
        merged_depth = 0.0
        if depth_map is not None:
            merged_depth = (a.mean_depth * a.area + b.mean_depth * b.area) / total_area

        return MaskRegion(
            mask=merged_mask,
            feature=merged_feature,
            area=int(merged_mask.sum()),
            bbox=merged_bbox,
            region_id=min(a.region_id, b.region_id),
            source_ids=merged_ids,
            mean_depth=merged_depth,
        )

    def _check_depth_consistency(self, a: MaskRegion, b: MaskRegion, depth_map: np.ndarray) -> bool:
        """Check if two regions have consistent depth values"""
        depth_diff = abs(a.mean_depth - b.mean_depth)
        return depth_diff < self.depth_diff_threshold

    def _compute_depth_score(self, a: MaskRegion, b: MaskRegion, depth_map: np.ndarray) -> float:
        """
        Compute depth consistency score (higher = more similar depth).
        Returns score in [0, 1] range.
        """
        depth_diff = abs(a.mean_depth - b.mean_depth)
        score = np.exp(-(depth_diff ** 2) / (2.0 * self.depth_affinity_sigma2))
        return float(score)

    @staticmethod
    def _bbox_gap(bbox_a: Tuple[int, int, int, int], bbox_b: Tuple[int, int, int, int]) -> int:
        ax0, ay0, ax1, ay1 = bbox_a
        bx0, by0, bx1, by1 = bbox_b
        x_gap = max(0, max(bx0 - ax1, ax0 - bx1))
        y_gap = max(0, max(by0 - ay1, ay0 - by1))
        return int(max(x_gap, y_gap))


class FeatureFieldPipeline:
    def __init__(
        self,
        config: FeatureFieldConfig,
        sam_generator: Optional[SAMMaskGenerator] = None,
        dino_extractor: Optional[DINOv2FeatureExtractor] = None,
    ) -> None:
        self.config = config
        sam_device = config.sam_device or config.device
        self.sam_generator = sam_generator or SAMMaskGenerator(
            checkpoint_path=config.sam_checkpoint,
            model_type=config.sam_model_type,
            device=sam_device,
            fallback_device=config.sam_fallback_device,
            generator_kwargs=config.sam_generator_kwargs,
            min_mask_area=config.min_mask_area,
        )
        self.edge_detector = LoGEdgeDetector(
            sigma=config.log_sigma,
            laplacian_ksize=config.laplacian_ksize
        )
        fallback_models = config.dino_fallback_models or ["dinov2_vits14_reg", "dinov2_vits14"]
        self.dino_extractor = dino_extractor or DINOv2FeatureExtractor(
            model_name=config.dino_model_name,
            device=config.device,
            fallback_models=fallback_models,
        )
        self.feature_lifter = MaskFeatureLifter(
            self.dino_extractor,
            max_long_edge=config.dino_max_long_edge,
            tile_size=config.dino_tile_size,
            tile_stride=config.dino_tile_stride,
        )
        self.feature_cache_dir = Path(config.dino_cache_dir).expanduser() if config.dino_cache_dir else None
        if self.feature_cache_dir:
            self.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        self.sam_max_long_edge = config.sam_max_long_edge
        self.dino_cache_precision = config.dino_cache_precision

        # Initialize depth estimator or depth cache
        self.depth_estimator = None
        self.depth_cache_dir = None

        if config.use_depth:
            # Option 1: Use precomputed depth maps from cache
            if config.depth_cache_dir:
                self.depth_cache_dir = Path(config.depth_cache_dir).expanduser()
                if not self.depth_cache_dir.exists():
                    print(f"Depth cache directory not found: {config.depth_cache_dir}")
                    config.depth_cache_dir = None
                else:
                    print(f"Using precomputed depth maps from: {config.depth_cache_dir}")

            # Option 2: Compute depth on-the-fly
            if not config.depth_cache_dir:
                try:
                    from utils.depth_estimator import DINOv2DepthEstimator
                    self.depth_estimator = DINOv2DepthEstimator(
                        method=config.depth_method,
                        device=config.device
                    )
                except Exception as e:
                    print(f"Failed to initialize depth estimator: {e}")
                    config.use_depth = False

        self.merger = HierarchicalMaskMerger(
            feature_sim_threshold=config.feature_sim_threshold,
            edge_strength_threshold=config.edge_strength_threshold,
            edge_penalty=config.edge_penalty,
            merge_score_threshold=config.merge_score_threshold,
            adjacency_dilation=config.adjacency_dilation,
            min_contact_ratio=config.min_contact_ratio,
            max_merge_iterations=config.max_merge_iterations,
            depth_diff_threshold=config.depth_diff_threshold if config.use_depth else None,
            depth_boundary_threshold=config.depth_boundary_threshold if config.use_depth else None,
            depth_weight=config.depth_weight if config.use_depth else 0.0,
            depth_affinity_sigma2=config.depth_affinity_sigma2,
            max_bbox_gap=config.adjacency_max_bbox_gap,
            feature_margin=config.feature_margin,
            depth_boundary_weight=config.depth_boundary_weight if config.use_depth else 0.0,
            feature_weight=config.feature_weight,
            normalize_merge_score=config.normalize_merge_score,
            boundary_reduction=config.boundary_reduction,
            boundary_percentile=config.boundary_percentile,
            enable_containment_merge=config.enable_containment_merge,
            containment_ratio_threshold=config.containment_ratio_threshold,
            containment_feature_threshold=config.containment_feature_threshold,
        )

    def process_image(self, image: np.ndarray, image_name: Optional[str] = None) -> Dict[str, object]:
        # Clear CUDA cache before processing
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sam_image, scale = self._prepare_sam_image(image)

        # Generate SAM masks with gradient disabled
        with torch.no_grad():
            sam_masks_small = self.sam_generator.generate(sam_image)

        # Clear cache after SAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sam_masks = self._rescale_masks(sam_masks_small, image.shape[:2], scale)
        if not sam_masks:
            return {
                "image_name": image_name,
                "regions": [],
                "edge_map": self.edge_detector.compute(image),
            }

        edge_map = self.edge_detector.compute(image)
        initial_masks = list(sam_masks)

        # Process DINO features with gradient disabled
        with torch.no_grad():
            feature_map = self._get_feature_map(image, image_name)

        # Clear cache after DINO
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Extract depth map if enabled
        depth_map = None
        if self.depth_cache_dir and image_name:
            # Load precomputed depth map
            depth_path = self.depth_cache_dir / f"{image_name}.npy"
            if depth_path.exists():
                depth_map = np.load(depth_path)
                depth_map = self._normalize_depth(depth_map)
                depth_map = self._resize_depth_to_shape(depth_map, image.shape[:2])
            else:
                print(f" Depth map not found: {depth_path}")

        elif self.depth_estimator is not None:
            # Compute depth on-the-fly
            with torch.no_grad():
                from PIL import Image as PILImage
                pil_image = PILImage.fromarray(image)
                depth_map = self._normalize_depth(self.depth_estimator.estimate(pil_image))
                depth_map = self._resize_depth_to_shape(depth_map, image.shape[:2])
                print(f" Depth extracted: {depth_map.shape}, range [{depth_map.min():.3f}, {depth_map.max():.3f}]")

            # Clear cache after depth estimation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        depth_gradients = None
        if depth_map is not None and self.config.use_depth:
            depth_gradients = self._compute_depth_gradients(depth_map)

        merged_regions = self.refine_masks(sam_masks, edge_map, feature_map, depth_map, depth_gradients,
                                           verbose=bool(image_name), image=image)

        return {
            "image_name": image_name,
            "regions": merged_regions,
            "initial_masks": initial_masks,
            "edge_map": edge_map,
            "depth_map": depth_map,  # Add depth map to output
        }

    def refine_masks(self, sam_masks, edge_map, feature_map, depth_map=None, depth_gradients=None,
                     verbose: bool = False, image: Optional[np.ndarray] = None, sam_predictor=None) -> List[MaskRegion]:
        """MCM on the SAM masks (+ optional filling of uncovered pixels). Region source ids index the SAM
        masks; residual regions created by the fill get the ids after them. Large uncovered regions are split
        with SAM point prompts when `image` and a SamPredictor (or this pipeline's SAM model) are available."""
        masks = list(sam_masks)
        n_sam = len(masks)
        fill_stats = None
        if self.config.fill_unassigned:
            from .mask_fill import fill_unassigned, sam_point_splitter
            splitter = None
            if self.config.fill_sam_prompts and image is not None:
                if sam_predictor is None and hasattr(self.sam_generator, "sam_model"):
                    from segment_anything import SamPredictor
                    sam_predictor = SamPredictor(self.sam_generator.sam_model)
                if sam_predictor is not None:
                    splitter = sam_point_splitter(sam_predictor, image)
            masks, fill_stats = fill_unassigned(masks, self.config.min_mask_area,
                                                self.config.fill_min_region_fraction, splitter)
        regions = self.feature_lifter.build_regions(masks, feature_map, depth_map)
        residuals = [r for r in regions if r.region_id >= n_sam]
        regions = [r for r in regions if r.region_id < n_sam]
        merged = self.merger.merge(regions, edge_map, depth_map, depth_gradients)
        if verbose:
            print(f" MCM merge: {len(regions)} -> {len(merged)} regions ({len(regions) - len(merged)} merges)")
        if residuals:
            from .mask_fill import attach_residuals
            merged, attached = attach_residuals(self.merger, merged, residuals, edge_map, depth_map, depth_gradients)
            if verbose:
                print(f" fill: {fill_stats['unassigned'] * 100:.1f}% unassigned, {len(residuals)} residual "
                      f"regions ({len(attached)} attached)")
        return merged

    def _get_feature_map(self, image: np.ndarray, image_name: Optional[str]) -> torch.Tensor:
        model_name = self._dino_model_name()
        if self.feature_cache_dir and image_name:
            cached = load_feature_from_cache(self.feature_cache_dir, image_name, model_name)
            if cached is not None:
                return cached
        feature_map = self.feature_lifter.compute_feature_map(image)
        if self.feature_cache_dir and image_name:
            save_feature_to_cache(self.feature_cache_dir, image_name, feature_map,
                                  precision=self.dino_cache_precision, model_name=model_name)
        return feature_map

    def _dino_model_name(self) -> str:
        return getattr(self.dino_extractor, "_loaded_model_name", None) or self.config.dino_model_name

    def _prepare_sam_image(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.sam_max_long_edge <= 0:
            return image, 1.0
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest <= self.sam_max_long_edge:
            return image, 1.0
        scale = self.sam_max_long_edge / float(longest)
        new_size = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        resized = Image.fromarray(image).resize(new_size, Image.BICUBIC)
        return np.array(resized), scale

    def _rescale_masks(
        self,
        masks: List[np.ndarray],
        target_shape: Tuple[int, int],
        scale: float,
    ) -> List[np.ndarray]:
        if not masks:
            return []
        target_h, target_w = target_shape
        if scale == 1.0 and all(mask.shape == (target_h, target_w) for mask in masks):
            return masks
        resized = []
        for mask in masks:
            if mask.shape == (target_h, target_w):
                resized.append(mask)
                continue
            mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
            upsampled = mask_img.resize((target_w, target_h), Image.NEAREST)
            resized.append(np.array(upsampled) > 0)
        return resized

    def _compute_depth_gradients(self, depth_map: np.ndarray) -> np.ndarray:
        """Compute normalized depth gradients for boundary suppression."""
        sigma = max(0.0, self.config.depth_gradient_sigma)
        if cv2 is not None:
            depth_smooth = cv2.GaussianBlur(depth_map, (0, 0), sigma) if sigma > 0 else depth_map
            grad_x = cv2.Sobel(depth_smooth, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(depth_smooth, cv2.CV_64F, 0, 1, ksize=3)
        else:
            depth_smooth = depth_map
            grad_y, grad_x = np.gradient(depth_smooth)

        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        grad_mag -= grad_mag.min()
        denom = grad_mag.max()
        if denom < 1e-8:
            return np.zeros_like(grad_mag, dtype=np.float32)
        grad_norm = grad_mag / denom
        return grad_norm.astype(np.float32)

    @staticmethod
    def _resize_depth_to_shape(depth_map: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        target_h, target_w = target_shape
        depth = np.asarray(depth_map, dtype=np.float32)
        if depth.shape == (target_h, target_w):
            return depth
        if depth.ndim != 2:
            depth = np.squeeze(depth)
            if depth.ndim != 2:
                raise ValueError(f"Depth map must be 2D after squeeze, got shape {depth_map.shape}")
        resized = Image.fromarray(depth).resize((target_w, target_h), Image.BILINEAR)
        return np.asarray(resized, dtype=np.float32)

    @staticmethod
    def _normalize_depth(depth_map: np.ndarray) -> np.ndarray:
        depth = np.asarray(depth_map, dtype=np.float32)
        finite = np.isfinite(depth)
        if not finite.any():
            return np.zeros_like(depth, dtype=np.float32)
        min_val = float(depth[finite].min())
        max_val = float(depth[finite].max())
        if max_val - min_val < 1e-8:
            return np.zeros_like(depth, dtype=np.float32)
        normalized = (depth - min_val) / (max_val - min_val)
        return np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
