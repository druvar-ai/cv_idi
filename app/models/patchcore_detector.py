"""PatchCore Normal-Only Feature Extractor, Greedy Coreset Memory Bank & Anomaly Detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from app.models.metadata import ModelArtifactMetadata, validate_artifact_integrity


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PatchCoreInferenceResult:
    """Structured output of PatchCore anomaly detection on a single image."""

    model_name: str
    device: str
    anomaly_score: float
    is_anomalous: bool
    threshold: float
    anomaly_map: np.ndarray            # float32 (H, W) raw upsampled anomaly map
    heatmap_vis: np.ndarray            # BGR uint8 overlay visualization
    inference_time_ms: float
    patch_grid_shape: Tuple[int, int]
    max_patch_coords: Tuple[int, int]  # (x, y) in original image coords


class PatchCoreFeatureExtractor(nn.Module):
    """Extracts and locally aggregates intermediate WideResNet-50-2 spatial features."""

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        layers: Sequence[str] = ("layer2", "layer3"),
        neighborhood_kernel_size: int = 3,
        target_embed_dim: Optional[int] = 1024,
        l2_normalize: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = list(layers)
        self.neighborhood_kernel_size = int(neighborhood_kernel_size)
        self.target_embed_dim = int(target_embed_dim) if target_embed_dim else None
        self.l2_normalize = bool(l2_normalize)

        if backbone_name == "wide_resnet50_2":
            weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.wide_resnet50_2(weights=weights)
        elif backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet50(weights=weights)
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet18(weights=weights)
        else:
            raise ValueError(f"Unsupported PatchCore backbone: {backbone_name}")

        self.backbone = backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self._features: Dict[str, torch.Tensor] = {}
        self._hooks: List[Any] = []
        modules = dict(self.backbone.named_modules())
        for layer_name in self.layers:
            if layer_name not in modules:
                raise ValueError(f"Layer '{layer_name}' not found in {backbone_name}")
            handle = modules[layer_name].register_forward_hook(self._make_hook(layer_name))
            self._hooks.append(handle)

        pad = self.neighborhood_kernel_size // 2
        self.local_pool = nn.AvgPool2d(
            kernel_size=self.neighborhood_kernel_size,
            stride=1,
            padding=pad,
        )

    def _make_hook(self, name: str):
        def hook(_module, _inp, output):
            self._features[name] = output
        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Extract patch embeddings (B*H_p*W_p, D) and patch spatial grid (H_p, W_p)."""
        self._features.clear()
        _ = self.backbone(x)

        pooled_maps: List[torch.Tensor] = []
        ref_hw: Optional[Tuple[int, int]] = None
        for idx, name in enumerate(self.layers):
            fmap = self.local_pool(self._features[name])
            if idx == 0:
                ref_hw = (fmap.shape[2], fmap.shape[3])
            elif (fmap.shape[2], fmap.shape[3]) != ref_hw:
                fmap = F.interpolate(fmap, size=ref_hw, mode="bilinear", align_corners=False)
            pooled_maps.append(fmap)

        concat = torch.cat(pooled_maps, dim=1)  # (B, C_total, H_p, W_p)
        b, c, hp, wp = concat.shape
        # Flatten spatial patches: (B * hp * wp, C_total)
        patches = concat.permute(0, 2, 3, 1).reshape(b * hp * wp, c)

        if self.target_embed_dim is not None and c != self.target_embed_dim:
            patches = F.adaptive_avg_pool1d(patches.unsqueeze(1), self.target_embed_dim).squeeze(1)

        if self.l2_normalize:
            patches = F.normalize(patches, p=2, dim=1)

        return patches, (hp, wp)


def preprocess_bgr_for_patchcore(
    image_bgr: np.ndarray,
    input_size: Tuple[int, int] = (320, 320),
) -> torch.Tensor:
    """Convert BGR uint8 image to normalized NCHW float32 tensor (1, 3, H, W)."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Invalid or empty image provided to PatchCore preprocessor.")
    if image_bgr.ndim == 2:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    elif image_bgr.shape[2] == 4:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(rgb, (input_size[1], input_size[0]), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normed = (arr - mean) / std
    tensor = torch.from_numpy(normed.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return tensor


def _single_stage_greedy_coreset(
    features: torch.Tensor,
    target_size: int,
    projection_dim: int,
    seed: int,
    run_device: torch.device,
) -> torch.Tensor:
    """Exact single-stage k-center greedy selection returning selected indices on CPU."""
    n_samples, feat_dim = features.shape
    if target_size >= n_samples:
        return torch.arange(n_samples, dtype=torch.long)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    if projection_dim and projection_dim < feat_dim:
        proj_mat = torch.randn(feat_dim, projection_dim, generator=gen, dtype=torch.float32) / np.sqrt(projection_dim)
        proj_mat = proj_mat.to(run_device)
        chunks = []
        for start in range(0, n_samples, 65536):
            batch = features[start : start + 65536].to(run_device, dtype=torch.float32)
            chunks.append(batch @ proj_mat)
        proj_feats = torch.cat(chunks, dim=0)
    else:
        proj_feats = features.to(run_device, dtype=torch.float32)

    start_idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
    selected_indices = torch.empty(target_size, dtype=torch.long, device="cpu")
    selected_indices[0] = start_idx

    norms_sq = torch.sum(proj_feats * proj_feats, dim=1)
    min_sq_dists = torch.clamp(
        norms_sq + norms_sq[start_idx] - 2.0 * (proj_feats @ proj_feats[start_idx]),
        min=0.0,
    )

    for i in range(1, target_size):
        next_idx = int(torch.argmax(min_sq_dists).item())
        selected_indices[i] = next_idx
        sq_dists = norms_sq + norms_sq[next_idx] - 2.0 * (proj_feats @ proj_feats[next_idx])
        min_sq_dists = torch.minimum(min_sq_dists, torch.clamp(sq_dists, min=0.0))
        if i % 1000 == 0 and proj_feats.is_cuda:
            torch.cuda.synchronize()

    return selected_indices


def greedy_coreset_subsample(
    features: torch.Tensor,
    coreset_ratio: float,
    projection_dim: int = 128,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perform deterministic k-center greedy coreset subsampling on patch features.

    Uses a deterministic Gaussian random projection to `projection_dim` (Roth et al.,
    PatchCore CVPR 2022). For large feature banks (>250k patches), uses a deterministic
    two-stage hierarchical greedy coreset (shard-level k-center reduction followed by
    global k-center selection) to bound memory and GPU kernel loop latency.
    """
    if not (0.0 < coreset_ratio <= 1.0):
        raise ValueError(f"coreset_ratio must be in (0, 1], got {coreset_ratio}")

    n_samples, _ = features.shape
    target_size = max(1, min(n_samples, int(round(n_samples * coreset_ratio))))
    if target_size >= n_samples:
        return features.clone(), torch.arange(n_samples, dtype=torch.long)

    run_device = device or features.device

    if n_samples <= 250_000:
        selected_indices = _single_stage_greedy_coreset(
            features=features,
            target_size=target_size,
            projection_dim=projection_dim,
            seed=seed,
            run_device=run_device,
        )
        return features[selected_indices].cpu(), selected_indices

    # Two-stage deterministic hierarchical greedy coreset for >250k patches
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    perm = torch.randperm(n_samples, generator=gen)
    num_shards = 16
    shard_size = (n_samples + num_shards - 1) // num_shards
    per_shard_keep = max(1, min(shard_size, int(np.ceil((target_size * 2.0) / num_shards))))

    candidate_indices_list: List[torch.Tensor] = []
    for s_idx in range(num_shards):
        s_start = s_idx * shard_size
        s_end = min(n_samples, s_start + shard_size)
        if s_start >= s_end:
            break
        shard_perm = perm[s_start:s_end]
        local_sel = _single_stage_greedy_coreset(
            features=features[shard_perm],
            target_size=min(len(shard_perm), per_shard_keep),
            projection_dim=projection_dim,
            seed=seed + s_idx + 1,
            run_device=run_device,
        )
        candidate_indices_list.append(shard_perm[local_sel])

    cand_indices = torch.cat(candidate_indices_list, dim=0)
    if len(cand_indices) <= target_size:
        return features[cand_indices].cpu(), cand_indices

    final_local = _single_stage_greedy_coreset(
        features=features[cand_indices],
        target_size=target_size,
        projection_dim=projection_dim,
        seed=seed + 999,
        run_device=run_device,
    )
    selected_indices = cand_indices[final_local]
    return features[selected_indices].cpu(), selected_indices


def render_anomaly_heatmap(
    image_bgr: np.ndarray,
    anomaly_map: np.ndarray,
    vmax: Optional[float] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay PatchCore anomaly score map onto the original BGR image."""
    base = image_bgr.copy()
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    h, w = base.shape[:2]
    amap = anomaly_map
    if amap.shape[:2] != (h, w):
        amap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)

    lo = float(np.min(amap))
    hi = float(vmax) if vmax is not None else float(np.max(amap))
    if hi <= lo + 1e-8:
        norm = np.zeros((h, w), dtype=np.uint8)
    else:
        clipped = np.clip((amap - lo) / (hi - lo), 0.0, 1.0)
        norm = (clipped * 255.0).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(base, 1.0 - alpha, heatmap_bgr, alpha, 0.0)
    return overlay


class PatchCoreAnomalyDetector:
    """Production PatchCore inference engine using a calibrated normal-only memory bank."""

    def __init__(
        self,
        artifact_dir: Path,
        device: Optional[str] = None,
        threshold_override: Optional[float] = None,
        verify_hash: bool = True,
        pretrained_backbone: bool = False,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.metadata: ModelArtifactMetadata = validate_artifact_integrity(
            self.artifact_dir, verify_hash=verify_hash
        )
        ckpt_path = self.artifact_dir / self.metadata.checkpoint_file

        if device is None or device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu" if (device.startswith("cuda") and not torch.cuda.is_available()) else device

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bank = payload["memory_bank"].to(dtype=torch.float32)
        self.memory_bank = bank.to(self.device)
        self.memory_bank_norm_sq = torch.sum(self.memory_bank ** 2, dim=1)  # (M,)

        cfg = payload.get("config", self.metadata.training_config)
        self.input_size: Tuple[int, int] = tuple(cfg.get("input_size", [320, 320]))
        self.n_neighbors: int = int(cfg.get("n_neighbors", 9))
        self.heatmap_sigma: float = float(cfg.get("heatmap_sigma", 4.0))

        self.threshold: float = float(
            threshold_override
            if threshold_override is not None
            else self.metadata.thresholds.get("image_threshold", 0.5)
        )

        self.extractor = PatchCoreFeatureExtractor(
            backbone_name=cfg.get("backbone", "wide_resnet50_2"),
            layers=cfg.get("layers", ["layer2", "layer3"]),
            neighborhood_kernel_size=int(cfg.get("neighborhood_kernel_size", 3)),
            target_embed_dim=cfg.get("target_embed_dim", 1024),
            l2_normalize=bool(cfg.get("l2_normalize", True)),
            pretrained=pretrained_backbone,
        ).to(self.device)

        # Load backbone state dict if saved alongside artifact for offline deployment
        backbone_file = self.artifact_dir / "backbone.pt"
        parent_backbone_file = self.artifact_dir.parent / "backbone.pt"
        if "backbone_state_dict" in payload:
            self.extractor.backbone.load_state_dict(payload["backbone_state_dict"])
        elif backbone_file.exists():
            self.extractor.backbone.load_state_dict(torch.load(backbone_file, map_location="cpu", weights_only=True))
        elif parent_backbone_file.exists():
            self.extractor.backbone.load_state_dict(torch.load(parent_backbone_file, map_location="cpu", weights_only=True))
        elif not pretrained_backbone:
            self.extractor = PatchCoreFeatureExtractor(
                backbone_name=cfg.get("backbone", "wide_resnet50_2"),
                layers=cfg.get("layers", ["layer2", "layer3"]),
                neighborhood_kernel_size=int(cfg.get("neighborhood_kernel_size", 3)),
                target_embed_dim=cfg.get("target_embed_dim", 1024),
                l2_normalize=bool(cfg.get("l2_normalize", True)),
                pretrained=True,
            ).to(self.device)

        self.extractor.eval()

    @torch.no_grad()
    def predict(
        self,
        image_bgr: np.ndarray,
        threshold: Optional[float] = None,
        render_vis: bool = True,
    ) -> PatchCoreInferenceResult:
        """Compute patch-level anomaly heatmap and image-level anomaly score."""
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise ValueError("Invalid or empty input image provided to PatchCoreAnomalyDetector.")

        orig_h, orig_w = image_bgr.shape[:2]
        thresh = float(threshold if threshold is not None else self.threshold)

        t0 = time.perf_counter()
        x = preprocess_bgr_for_patchcore(image_bgr, input_size=self.input_size).to(self.device)
        patch_feats, (hp, wp) = self.extractor(x)  # (N_patches, D)

        # Exact Euclidean distance to memory bank: sqrt(||q||^2 + ||b||^2 - 2 q.b^T)
        q_norm_sq = torch.sum(patch_feats ** 2, dim=1, keepdim=True)  # (N, 1)
        dists_sq = torch.clamp(
            q_norm_sq + self.memory_bank_norm_sq.unsqueeze(0) - 2.0 * (patch_feats @ self.memory_bank.T),
            min=0.0,
        )
        dists = torch.sqrt(dists_sq)

        k = min(self.n_neighbors, self.memory_bank.shape[0])
        if k > 1:
            knn_dists, _ = torch.topk(dists, k=k, dim=1, largest=False)
            min_dists = knn_dists[:, 0]
            # Image-level PatchCore neighborhood reweighting on the max-scoring patch
            max_idx = int(torch.argmax(min_dists).item())
            s_star = float(min_dists[max_idx].item())
            neighbor_scores = knn_dists[max_idx]
            weights = torch.softmax(neighbor_scores, dim=0)
            # Standard PatchCore reweighting: s = (1 - w_0) * s*
            image_score = float((1.0 - weights[0].item()) * s_star) if s_star > 0 else 0.0
            # Keep fallback when k neighbors have identical distances
            if image_score == 0.0 and s_star > 0.0:
                image_score = s_star
        else:
            min_dists = torch.min(dists, dim=1).values
            max_idx = int(torch.argmax(min_dists).item())
            image_score = float(min_dists[max_idx].item())

        patch_map = min_dists.reshape(hp, wp).detach().cpu().numpy().astype(np.float32)
        anomaly_map = cv2.resize(patch_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        if self.heatmap_sigma > 0:
            ksize = int(2 * round(3 * self.heatmap_sigma) + 1)
            anomaly_map = cv2.GaussianBlur(anomaly_map, (ksize, ksize), sigmaX=self.heatmap_sigma)

        max_y, max_x = np.unravel_index(int(np.argmax(anomaly_map)), anomaly_map.shape)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        vis = (
            render_anomaly_heatmap(image_bgr, anomaly_map, vmax=max(thresh * 1.5, float(anomaly_map.max())))
            if render_vis
            else np.empty((0, 0, 3), dtype=np.uint8)
        )

        return PatchCoreInferenceResult(
            model_name=self.metadata.model_name,
            device=self.device,
            anomaly_score=round(image_score, 6),
            is_anomalous=bool(image_score >= thresh),
            threshold=thresh,
            anomaly_map=anomaly_map,
            heatmap_vis=vis,
            inference_time_ms=round(elapsed_ms, 2),
            patch_grid_shape=(hp, wp),
            max_patch_coords=(int(max_x), int(max_y)),
        )
