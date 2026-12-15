"""PatchCore Normal-Only Training, Coreset Benchmarking, and Threshold Calibration."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, roc_curve
import torch
import yaml

from app.models.metadata import ModelArtifactMetadata, compute_sha256
from app.models.patchcore_detector import (
    PatchCoreAnomalyDetector,
    PatchCoreFeatureExtractor,
    greedy_coreset_subsample,
    preprocess_bgr_for_patchcore,
)


def _verify_normal_only_paths(image_paths: Sequence[Path]) -> None:
    """Safety guard: ensure no defective _test.jpg images enter normal-only training."""
    if not image_paths:
        raise ValueError("PatchCore normal-only training requires at least 1 normal image.")
    for p in image_paths:
        name = p.name.lower()
        if "_test" in name or "defect" in name:
            raise ValueError(f"Normal-only validation failed! Non-normal image path detected: {p}")


def _extract_normal_bank_features(
    image_paths: Sequence[Path],
    extractor: PatchCoreFeatureExtractor,
    input_size: Tuple[int, int],
    device: str,
    batch_size: int = 16,
) -> torch.Tensor:
    """Extract patch features across all normal training images into preallocated float16 CPU RAM."""
    out_tensor: Optional[torch.Tensor] = None
    patches_per_img = 0
    write_pos = 0
    tensors: List[torch.Tensor] = []

    for idx, p in enumerate(image_paths):
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Unable to read normal training image: {p}")
        tensors.append(preprocess_bgr_for_patchcore(img, input_size=input_size))

        if len(tensors) == batch_size or idx == len(image_paths) - 1:
            n_imgs_batch = len(tensors)
            batch = torch.cat(tensors, dim=0).to(device)
            feats, (hp, wp) = extractor(batch)
            feats_half = feats.to(dtype=torch.float16, device="cpu")
            if out_tensor is None:
                patches_per_img = hp * wp
                total_patches = len(image_paths) * patches_per_img
                out_tensor = torch.empty((total_patches, feats_half.shape[1]), dtype=torch.float16)
            n_rows = n_imgs_batch * patches_per_img
            out_tensor[write_pos : write_pos + n_rows] = feats_half
            write_pos += n_rows
            tensors.clear()

    assert out_tensor is not None
    return out_tensor[:write_pos]


def calibrate_threshold_youden_f1(
    y_true: Sequence[int],
    y_scores: Sequence[float],
) -> Dict[str, float]:
    """Select an operating threshold on validation data balancing F1 and normal FPR."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_scores, dtype=float)
    auroc = float(roc_auc_score(y_t, y_s))

    fprs, tprs, thresholds = roc_curve(y_t, y_s)
    best_f1 = -1.0
    best_thresh = float(np.median(y_s))
    best_metrics = {}

    for th in thresholds:
        if not np.isfinite(th):
            continue
        preds = (y_s >= th).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_t, preds, average="binary", zero_division=0)
        tn = int(np.sum((y_t == 0) & (preds == 0)))
        fp = int(np.sum((y_t == 0) & (preds == 1)))
        fpr = fp / max(1, tn + fp)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thresh = float(th)
            best_metrics = {
                "threshold": round(best_thresh, 6),
                "val_f1": round(float(f1), 4),
                "val_precision": round(float(prec), 4),
                "val_recall": round(float(rec), 4),
                "val_fpr_normal": round(float(fpr), 4),
            }

    best_metrics["val_image_auroc"] = round(auroc, 4)
    return best_metrics


def train_and_benchmark_patchcore(
    config_path: Path = Path("configs/patchcore_bare_pcb.yaml"),
    coreset_ratios: Optional[Sequence[float]] = None,
    max_train_samples: Optional[int] = None,
    allow_cpu: bool = False,
) -> ModelArtifactMetadata:
    """Fit PatchCore normal-only memory bank, benchmark coreset ratios on val, and save best."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    prep_cfg = cfg["preprocessing"]
    agg_cfg = cfg["feature_aggregation"]
    cs_cfg = cfg["coreset"]
    sc_cfg = cfg["scoring"]
    ds_cfg = cfg["dataset"]

    cuda_ok = torch.cuda.is_available()
    if not cuda_ok and not allow_cpu:
        raise RuntimeError("CUDA GPU unavailable. Run PatchCore training in WSL CUDA environment or pass allow_cpu=True.")
    device = "cuda:0" if cuda_ok else "cpu"

    manifest_path = Path(ds_cfg["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_hash = manifest["split_hash"]

    # Normal-only training images (deduplicated unique templates from train split)
    train_records = [r for r in manifest["splits"]["train"] if r.get("is_unique_template_in_split", True)]
    if max_train_samples is not None:
        train_records = train_records[: int(max_train_samples)]
    elif cs_cfg.get("max_train_samples") is not None:
        train_records = train_records[: int(cs_cfg["max_train_samples"])]

    normal_train_paths = [Path(r["template_image"]) for r in train_records]
    _verify_normal_only_paths(normal_train_paths)

    # Validation images (normal + defective from held-out val groups)
    val_records = manifest["splits"]["val"]
    val_items: List[Tuple[Path, int]] = []
    for r in val_records:
        val_items.append((Path(r["template_image"]), 0))
        val_items.append((Path(r["test_image"]), 1))

    input_size = tuple(prep_cfg["input_size"])
    t_start = time.perf_counter()

    extractor = PatchCoreFeatureExtractor(
        backbone_name=model_cfg["backbone"],
        layers=model_cfg["layers"],
        neighborhood_kernel_size=int(agg_cfg["neighborhood_kernel_size"]),
        target_embed_dim=agg_cfg.get("target_embed_dim"),
        l2_normalize=bool(agg_cfg.get("l2_normalize", True)),
        pretrained=True,
    ).to(device)
    extractor.eval()

    print(f"Extracting normal-only features for {len(normal_train_paths)} images on {device}...", flush=True)
    t_feat0 = time.perf_counter()
    raw_features = _extract_normal_bank_features(
        image_paths=normal_train_paths,
        extractor=extractor,
        input_size=input_size,
        device=device,
        batch_size=8,
    )
    feat_extract_sec = time.perf_counter() - t_feat0
    print(f"Extracted raw_features={tuple(raw_features.shape)} in {feat_extract_sec:.1f}s", flush=True)

    ratios = list(coreset_ratios) if coreset_ratios is not None else list(cs_cfg.get("candidate_ratios", [0.10, 0.05]))
    artifact_dir = Path(model_cfg["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    backbone_path = artifact_dir / "backbone.pt"
    if not backbone_path.exists():
        backbone_state = {k: v.cpu() for k, v in extractor.backbone.state_dict().items()}
        torch.save(backbone_state, backbone_path)
        del backbone_state
    del extractor
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()
    storage_dtype = torch.float16 if cs_cfg.get("storage_dtype", "float16") == "float16" else torch.float32

    saved_config = {
        "backbone": model_cfg["backbone"],
        "layers": model_cfg["layers"],
        "input_size": list(input_size),
        "neighborhood_kernel_size": int(agg_cfg["neighborhood_kernel_size"]),
        "target_embed_dim": agg_cfg.get("target_embed_dim"),
        "l2_normalize": bool(agg_cfg.get("l2_normalize", True)),
        "n_neighbors": int(sc_cfg["n_neighbors"]),
        "heatmap_sigma": float(sc_cfg["heatmap_sigma"]),
    }

    # Build all candidate coresets first, then free raw_features before val evaluation
    built_candidates: List[Dict[str, Any]] = []
    raw_patch_count = int(raw_features.shape[0])
    for ratio in ratios:
        print(f"Building greedy coreset ratio={ratio:.3f}...", flush=True)
        t_cs0 = time.perf_counter()
        coreset, _ = greedy_coreset_subsample(
            features=raw_features,
            coreset_ratio=float(ratio),
            projection_dim=int(cs_cfg.get("projection_dim", 128)),
            seed=int(cs_cfg.get("seed", 42)),
            device=torch.device(device),
        )
        cs_sec = time.perf_counter() - t_cs0

        cand_dir = artifact_dir / f"_bench_{ratio:.3f}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        cand_ckpt = cand_dir / "patchcore_bank.pt"
        torch.save(
            {
                "memory_bank": coreset.to(dtype=storage_dtype),
                "config": saved_config,
            },
            cand_ckpt,
        )
        temp_meta = ModelArtifactMetadata(
            model_name=model_cfg["name"],
            architecture=f"PatchCore ({model_cfg['backbone']})",
            dataset_split_hash=split_hash,
            training_config=saved_config,
            checkpoint_file="patchcore_bank.pt",
            checkpoint_sha256=compute_sha256(cand_ckpt),
            thresholds={"image_threshold": 0.5},
        )
        temp_meta.save(cand_dir / "metadata.json")
        built_candidates.append(
            {
                "ratio": float(ratio),
                "cand_dir": cand_dir,
                "cand_ckpt": cand_ckpt,
                "coreset_patches": int(coreset.shape[0]),
                "feature_dim": int(coreset.shape[1]),
                "coreset_build_sec": round(cs_sec, 2),
            }
        )

    del raw_features
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()

    benchmarks: List[Dict[str, Any]] = []
    best_entry: Optional[Dict[str, Any]] = None
    best_ckpt_temp: Optional[Path] = None

    for cand in built_candidates:
        ratio = cand["ratio"]
        cand_dir = cand["cand_dir"]
        cand_ckpt = cand["cand_ckpt"]
        detector = PatchCoreAnomalyDetector(cand_dir, device=device, verify_hash=False)
        y_true: List[int] = []
        y_scores: List[float] = []
        latencies: List[float] = []
        for img_p, label in val_items:
            img = cv2.imread(str(img_p))
            res = detector.predict(img, render_vis=False)
            y_true.append(label)
            y_scores.append(res.anomaly_score)
            latencies.append(res.inference_time_ms)

        cal = calibrate_threshold_youden_f1(y_true, y_scores)
        bank_mb = round(cand_ckpt.stat().st_size / (1024 * 1024), 2)
        entry = {
            "coreset_ratio": ratio,
            "total_normal_images": len(normal_train_paths),
            "total_raw_patches": raw_patch_count,
            "coreset_patches": cand["coreset_patches"],
            "feature_dim": cand["feature_dim"],
            "coreset_build_sec": cand["coreset_build_sec"],
            "artifact_size_mb": bank_mb,
            "val_median_latency_ms": round(float(np.median(latencies)), 2),
            **cal,
        }
        benchmarks.append(entry)
        print(
            f"[PatchCore ratio={ratio:.2f}] patches={cand['coreset_patches']} "
            f"AUROC={cal['val_image_auroc']} F1={cal['val_f1']} FPR={cal['val_fpr_normal']} "
            f"size={bank_mb}MB lat={entry['val_median_latency_ms']}ms",
            flush=True,
        )

        if best_entry is None or (entry["val_image_auroc"], entry["val_f1"]) > (
            best_entry["val_image_auroc"],
            best_entry["val_f1"],
        ):
            best_entry = entry
            best_ckpt_temp = cand_ckpt
        del detector
        gc.collect()

    assert best_entry is not None and best_ckpt_temp is not None
    final_ckpt = artifact_dir / "patchcore_bank.pt"
    shutil.copy2(best_ckpt_temp, final_ckpt)

    # Clean up temporary benchmark subdirs
    for p in artifact_dir.glob("_bench_*"):
        shutil.rmtree(p, ignore_errors=True)

    total_duration = time.perf_counter() - t_start
    peak_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1) if cuda_ok else 0.0

    metadata = ModelArtifactMetadata(
        model_name=model_cfg["name"],
        architecture=f"PatchCore ({model_cfg['backbone']}, layers={model_cfg['layers']})",
        training_dataset="DeepPCB normal-only templates (train split unique _temp.jpg)",
        dataset_split_hash=split_hash,
        training_config={
            **saved_config,
            "coreset_ratio": best_entry["coreset_ratio"],
            "projection_dim": int(cs_cfg.get("projection_dim", 128)),
            "seed": int(cs_cfg.get("seed", 42)),
            "storage_dtype": cs_cfg.get("storage_dtype", "float16"),
            "normal_train_images": len(normal_train_paths),
            "raw_patches": raw_patch_count,
            "coreset_patches": best_entry["coreset_patches"],
        },
        checkpoint_file="patchcore_bank.pt",
        checkpoint_sha256=compute_sha256(final_ckpt),
        class_mapping={"0": "normal", "1": "anomalous"},
        thresholds={
            "image_threshold": best_entry["threshold"],
            "calibration_split": "val (200 normal + 200 defective)",
        },
        metrics={
            "selected_coreset_benchmark": best_entry,
            "all_coreset_benchmarks": benchmarks,
            "feature_extraction_sec": round(feat_extract_sec, 2),
            "note_pixel_metrics": "DeepPCB provides bounding boxes only (no pixel segmentation masks); pixel AUROC/AUPRO not directly computable.",
        },
        hardware={
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
            "peak_vram_mb": peak_vram,
            "torch_version": torch.__version__,
        },
        training_duration_sec=round(total_duration, 2),
        license_info={
            "backbone": "torchvision WideResNet-50-2 (BSD-3-Clause, ImageNet-1K pretrained)",
            "dataset": "DeepPCB (MIT License, research attribution)",
        },
    )
    metadata.save(artifact_dir / "metadata.json")
    return metadata
