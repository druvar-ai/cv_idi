"""Reproducible YOLO11 Training & Validation Pipeline for Bare PCB Inspection."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, Optional
import yaml

from app.models.metadata import ModelArtifactMetadata, compute_sha256
from app.training.dataset_prep import DEEPPCB_TO_YOLO_CLASS, YOLO_CLASS_NAMES


def _read_results_csv(csv_path: Path) -> Dict[str, Any]:
    if not csv_path.exists():
        return {}
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {}
            for k, v in row.items():
                ks = k.strip()
                vs = v.strip() if isinstance(v, str) else v
                try:
                    cleaned[ks] = float(vs)
                except (TypeError, ValueError):
                    cleaned[ks] = vs
            rows.append(cleaned)
    if not rows:
        return {}
    return {
        "total_epochs_logged": len(rows),
        "last_epoch": rows[-1],
        "history": rows,
    }


def train_yolo_candidate(
    model_name: str,
    pretrained_weights: str,
    artifact_dir: Path,
    config_path: Path = Path("configs/yolo_bare_pcb.yaml"),
    epochs_override: Optional[int] = None,
    batch_override: Optional[int] = None,
    resume: bool = False,
    allow_cpu: bool = False,
    export_onnx: bool = True,
    run_project: Path = Path("runs/yolo_bare_pcb"),
) -> ModelArtifactMetadata:
    """Train and validate a YOLO11 candidate model and persist artifact + metadata."""
    import torch
    from ultralytics import YOLO

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    tr_cfg = dict(cfg["training"])
    inf_cfg = cfg["inference"]

    if epochs_override is not None:
        tr_cfg["epochs"] = int(epochs_override)
    if batch_override is not None:
        tr_cfg["batch"] = int(batch_override)

    cuda_ok = torch.cuda.is_available()
    if not cuda_ok and not allow_cpu:
        raise RuntimeError(
            "CUDA GPU is not available in this Python environment. "
            "Run training inside the CUDA-enabled WSL environment or pass allow_cpu=True for small tests."
        )
    device = 0 if cuda_ok else "cpu"
    hw_info = {
        "device": "cuda:0" if cuda_ok else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1) if cuda_ok else 0.0,
        "torch_version": torch.__version__,
    }

    manifest_path = Path(ds_cfg["manifest_path"])
    split_hash = ""
    if manifest_path.exists():
        split_hash = json.loads(manifest_path.read_text(encoding="utf-8")).get("split_hash", "")

    data_yaml = Path(ds_cfg["data_yaml"]).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {data_yaml}")

    run_name = f"{model_name}_e{tr_cfg['epochs']}"
    run_project_abs = run_project.resolve()
    last_ckpt = run_project_abs / run_name / "weights" / "last.pt"

    if resume and last_ckpt.exists():
        model = YOLO(str(last_ckpt))
        resume_flag = True
    else:
        model = YOLO(pretrained_weights)
        resume_flag = False

    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml),
        imgsz=int(ds_cfg["imgsz"]),
        epochs=int(tr_cfg["epochs"]),
        patience=int(tr_cfg["patience"]),
        batch=int(tr_cfg["batch"]),
        workers=int(tr_cfg["workers"]),
        cache=tr_cfg.get("cache", False),
        seed=int(tr_cfg["seed"]),
        deterministic=bool(tr_cfg["deterministic"]),
        optimizer=str(tr_cfg["optimizer"]),
        lr0=float(tr_cfg["lr0"]),
        lrf=float(tr_cfg["lrf"]),
        cos_lr=bool(tr_cfg["cos_lr"]),
        warmup_epochs=float(tr_cfg["warmup_epochs"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        amp=bool(tr_cfg["amp"]) and cuda_ok,
        hsv_h=float(tr_cfg["hsv_h"]),
        hsv_s=float(tr_cfg["hsv_s"]),
        hsv_v=float(tr_cfg["hsv_v"]),
        degrees=float(tr_cfg["degrees"]),
        translate=float(tr_cfg["translate"]),
        scale=float(tr_cfg["scale"]),
        fliplr=float(tr_cfg["fliplr"]),
        flipud=float(tr_cfg["flipud"]),
        mosaic=float(tr_cfg["mosaic"]),
        mixup=float(tr_cfg["mixup"]),
        device=device,
        project=str(run_project_abs),
        name=run_name,
        exist_ok=True,
        resume=resume_flag,
        verbose=True,
    )
    train_duration = time.perf_counter() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if cuda_ok else 0.0
    hw_info["peak_train_vram_mb"] = peak_vram_mb

    save_dir = Path(model.trainer.save_dir)
    best_src = save_dir / "weights" / "best.pt"
    if not best_src.exists():
        best_src = save_dir / "weights" / "last.pt"
    if not best_src.exists():
        raise FileNotFoundError(f"Trained checkpoint not found in {save_dir / 'weights'}")

    # Run validation on best checkpoint on val split
    best_model = YOLO(str(best_src))
    val_res = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(ds_cfg["imgsz"]),
        device=device,
        verbose=False,
    )

    per_class_ap50 = {}
    if hasattr(val_res.box, "ap50") and val_res.box.ap50 is not None:
        for idx, ap in enumerate(val_res.box.ap50.tolist()):
            cname = YOLO_CLASS_NAMES[idx] if idx < len(YOLO_CLASS_NAMES) else str(idx)
            per_class_ap50[cname] = round(float(ap), 4)

    val_metrics = {
        "val_precision": round(float(val_res.box.mp), 4),
        "val_recall": round(float(val_res.box.mr), 4),
        "val_map50": round(float(val_res.box.map50), 4),
        "val_map50_95": round(float(val_res.box.map), 4),
        "val_per_class_ap50": per_class_ap50,
        "training_log_summary": _read_results_csv(save_dir / "results.csv").get("last_epoch", {}),
    }

    # Copy best checkpoint and training CSV to artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dst = artifact_dir / "best.pt"
    shutil.copy2(best_src, ckpt_dst)
    if (save_dir / "results.csv").exists():
        shutil.copy2(save_dir / "results.csv", artifact_dir / "results.csv")

    onnx_name = None
    onnx_hash = None
    if export_onnx:
        try:
            exported = best_model.export(format="onnx", imgsz=int(ds_cfg["imgsz"]), simplify=False)
            exported_path = Path(exported)
            if exported_path.exists():
                onnx_dst = artifact_dir / "best.onnx"
                shutil.copy2(exported_path, onnx_dst)
                onnx_name = "best.onnx"
                onnx_hash = compute_sha256(onnx_dst)
        except Exception as exc:
            val_metrics["onnx_export_warning"] = str(exc)

    metadata = ModelArtifactMetadata(
        model_name=f"{model_name}_bare_pcb",
        architecture=model_name,
        training_dataset="DeepPCB (group-disjoint train split, 775 pairs)",
        dataset_split_hash=split_hash,
        training_config=tr_cfg,
        checkpoint_file="best.pt",
        checkpoint_sha256=compute_sha256(ckpt_dst),
        onnx_file=onnx_name,
        onnx_sha256=onnx_hash,
        class_mapping={
            "yolo_names": YOLO_CLASS_NAMES,
            "raw_deeppcb_to_yolo": {str(k): {"yolo_id": v[0], "name": v[1]} for k, v in DEEPPCB_TO_YOLO_CLASS.items()},
        },
        thresholds={
            "conf_threshold": float(inf_cfg["conf_threshold"]),
            "iou_threshold": float(inf_cfg["iou_threshold"]),
        },
        metrics=val_metrics,
        hardware=hw_info,
        training_duration_sec=round(train_duration, 2),
        license_info={
            "implementation_package": "ultralytics (AGPL-3.0)",
            "pretrained_weights": f"{pretrained_weights} (Ultralytics AGPL-3.0)",
            "dataset": "DeepPCB (MIT License, research attribution)",
        },
    )
    metadata.save(artifact_dir / "metadata.json")
    return metadata
