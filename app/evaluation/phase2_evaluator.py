"""Independent, Reproducible Phase 2 Performance Evaluation & Phase 1 vs Phase 2 Comparison."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

from app.config import get_config
from app.evaluation.metrics import compute_iou, compute_detection_metrics
from app.inference.bare_pcb_router import BarePCBRouter, PHASE1_TO_CANONICAL_NAME
from app.inspection.bare_pcb.pipeline import BarePCBInspectionPipeline
from app.models.patchcore_detector import PatchCoreAnomalyDetector
from app.models.yolo_detector import YOLO11DefectDetector
from app.training.dataset_prep import YOLO_CLASS_NAMES, parse_deeppcb_annotation


def _load_split_items(manifest: Dict[str, Any], split_name: str, unseen_only: bool = False) -> List[Dict[str, Any]]:
    items = list(manifest["splits"][split_name])
    if unseen_only:
        items = [r for r in items if r.get("is_unseen_group", False)]
    return items


def _load_gt_boxes_canonical(ann_path: Path) -> Tuple[List[Tuple[int, int, int, int]], List[str]]:
    boxes_obj, _ = parse_deeppcb_annotation(ann_path)
    boxes = [(b.x1, b.y1, b.x2, b.y2) for b in boxes_obj]
    classes = [b.class_name for b in boxes_obj]
    return boxes, classes


def _compute_class_aware_pr(
    all_gt_boxes: List[List[Tuple[int, int, int, int]]],
    all_gt_classes: List[List[str]],
    all_pred_boxes: List[List[Tuple[int, int, int, int]]],
    all_pred_classes: List[List[str]],
    class_names: Sequence[str],
    iou_threshold: float = 0.33,
) -> Dict[str, Any]:
    """Compute class-aware TP/FP/FN, confusion matrix, and per-class P/R/F1."""
    n_cls = len(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    # Confusion matrix: rows = GT (0..n_cls-1, n_cls=background/FP), cols = Pred (0..n_cls-1, n_cls=missed/FN)
    cm = np.zeros((n_cls + 1, n_cls + 1), dtype=int)

    class_stats = {c: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0} for c in class_names}
    matched_ious: List[float] = []

    for gt_boxes, gt_cls, pred_boxes, pred_cls in zip(all_gt_boxes, all_gt_classes, all_pred_boxes, all_pred_classes):
        for g in gt_cls:
            if g in class_stats:
                class_stats[g]["gt"] += 1
        for p in pred_cls:
            if p in class_stats:
                class_stats[p]["pred"] += 1

        matched_gt: set[int] = set()
        for p_box, p_c in zip(pred_boxes, pred_cls):
            best_iou = 0.0
            best_g_idx = -1
            for g_idx, g_box in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_g_idx = g_idx

            if best_iou >= iou_threshold and best_g_idx >= 0:
                matched_gt.add(best_g_idx)
                matched_ious.append(best_iou)
                g_c = gt_cls[best_g_idx]
                gi = cls_to_idx.get(g_c, n_cls)
                pi = cls_to_idx.get(p_c, n_cls)
                cm[gi, pi] += 1
                if p_c == g_c and p_c in class_stats:
                    class_stats[p_c]["tp"] += 1
                else:
                    if p_c in class_stats:
                        class_stats[p_c]["fp"] += 1
                    if g_c in class_stats:
                        class_stats[g_c]["fn"] += 1
            else:
                pi = cls_to_idx.get(p_c, n_cls)
                cm[n_cls, pi] += 1  # Background FP
                if p_c in class_stats:
                    class_stats[p_c]["fp"] += 1

        for g_idx, g_c in enumerate(gt_cls):
            if g_idx not in matched_gt:
                gi = cls_to_idx.get(g_c, n_cls)
                cm[gi, n_cls] += 1  # Missed FN
                if g_c in class_stats:
                    class_stats[g_c]["fn"] += 1

    # Class-agnostic localization metrics (preserving Phase 1 compute_detection_metrics)
    loc_tp = loc_fp = loc_fn = 0
    for gt_boxes, pred_boxes in zip(all_gt_boxes, all_pred_boxes):
        tp, fp, fn, _ = compute_detection_metrics(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        loc_tp += tp
        loc_fp += fp
        loc_fn += fn

    loc_p = loc_tp / max(1e-6, loc_tp + loc_fp)
    loc_r = loc_tp / max(1e-6, loc_tp + loc_fn)
    loc_f1 = 2 * loc_p * loc_r / max(1e-6, loc_p + loc_r)

    cls_tp = sum(s["tp"] for s in class_stats.values())
    cls_fp = sum(s["fp"] for s in class_stats.values())
    cls_fn = sum(s["fn"] for s in class_stats.values())
    cls_p = cls_tp / max(1e-6, cls_tp + cls_fp)
    cls_r = cls_tp / max(1e-6, cls_tp + cls_fn)
    cls_f1 = 2 * cls_p * cls_r / max(1e-6, cls_p + cls_r)

    per_class = {}
    for c, s in class_stats.items():
        p = s["tp"] / max(1e-6, s["pred"]) if s["pred"] > 0 else 0.0
        r = s["tp"] / max(1e-6, s["gt"]) if s["gt"] > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[c] = {
            "gt": s["gt"],
            "pred": s["pred"],
            "tp": s["tp"],
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    return {
        "iou_threshold": iou_threshold,
        "localization_agnostic": {
            "tp": loc_tp,
            "fp": loc_fp,
            "fn": loc_fn,
            "precision": round(loc_p, 4),
            "recall": round(loc_r, 4),
            "f1": round(loc_f1, 4),
        },
        "class_aware": {
            "tp": cls_tp,
            "fp": cls_fp,
            "fn": cls_fn,
            "precision": round(cls_p, 4),
            "recall": round(cls_r, 4),
            "f1": round(cls_f1, 4),
        },
        "mean_matched_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix_labels": list(class_names) + ["background_or_missed"],
        "confusion_matrix": cm.tolist(),
    }


def _benchmark_latency_ms(fn, images: List[np.ndarray], warmup: int = 5) -> Dict[str, float]:
    if not images:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    for i in range(min(warmup, len(images))):
        fn(images[i])
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times: List[float] = []
    for im in images:
        t0 = time.perf_counter()
        fn(im)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    med_ms = float(np.median(times))
    p95_ms = float(np.percentile(times, 95))
    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(med_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps_mean": round(1000.0 / max(1e-3, mean_ms), 1),
        "fps_median": round(1000.0 / max(1e-3, med_ms), 1),
    }


def evaluate_yolo_model(
    artifact_dir: Path,
    manifest: Dict[str, Any],
    split_name: str = "test",
    unseen_only: bool = False,
    conf_threshold: Optional[float] = None,
    iou_threshold_eval: float = 0.33,
) -> Dict[str, Any]:
    """Evaluate a YOLO11 checkpoint using Ultralytics mAP + class-aware PR + latency/VRAM."""
    import torch
    from ultralytics import YOLO

    detector = YOLO11DefectDetector(artifact_dir, device="auto", conf_threshold=conf_threshold)
    eval_conf = float(detector.conf_threshold)
    items = _load_split_items(manifest, split_name, unseen_only=unseen_only)

    all_gt_boxes, all_gt_cls = [], []
    all_pred_boxes, all_pred_cls = [], []
    test_imgs: List[np.ndarray] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for rec in items:
        img = cv2.imread(rec["test_image"])
        test_imgs.append(img)
        gt_b, gt_c = _load_gt_boxes_canonical(Path(rec["source_annotation"]))
        res = detector.predict(img, conf_threshold=eval_conf, render_vis=False)
        all_gt_boxes.append(gt_b)
        all_gt_cls.append(gt_c)
        all_pred_boxes.append([d.bbox for d in res.detections])
        all_pred_cls.append([d.class_name for d in res.detections])

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    lat = _benchmark_latency_ms(lambda im: detector.predict(im, conf_threshold=eval_conf, render_vis=False), test_imgs[:100])

    # Also compute Ultralytics mAP@0.5 and mAP@0.5:0.95 when split is val or test
    map_metrics = {}
    if split_name in ("val", "test") and not unseen_only:
        u_model = YOLO(str(detector.ckpt_path))
        u_res = u_model.val(
            data=str(Path("datasets/yolo_bare_pcb/data.yaml").resolve()),
            split=split_name,
            imgsz=640,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )
        per_cls_ap50 = {}
        if hasattr(u_res.box, "ap50") and u_res.box.ap50 is not None:
            for idx, ap in enumerate(u_res.box.ap50.tolist()):
                per_cls_ap50[YOLO_CLASS_NAMES[idx]] = round(float(ap), 4)
        map_metrics = {
            "ultralytics_precision": round(float(u_res.box.mp), 4),
            "ultralytics_recall": round(float(u_res.box.mr), 4),
            "map50": round(float(u_res.box.map50), 4),
            "map50_95": round(float(u_res.box.map), 4),
            "per_class_ap50": per_cls_ap50,
        }

    pr_metrics = _compute_class_aware_pr(
        all_gt_boxes, all_gt_cls, all_pred_boxes, all_pred_cls, YOLO_CLASS_NAMES, iou_threshold=iou_threshold_eval
    )
    ckpt_mb = round(detector.ckpt_path.stat().st_size / (1024 * 1024), 2)

    return {
        "model_name": detector.metadata.model_name,
        "architecture": detector.metadata.architecture,
        "split": f"{split_name}{'_unseen_groups' if unseen_only else ''}",
        "num_images": len(items),
        "device": detector.device,
        "model_size_mb": ckpt_mb,
        "peak_infer_vram_mb": peak_vram,
        "latency": lat,
        "ultralytics_map": map_metrics,
        "detection_metrics": pr_metrics,
    }


def evaluate_classical_bare_pcb(
    manifest: Dict[str, Any],
    split_name: str = "test",
    unseen_only: bool = False,
    iou_threshold_eval: float = 0.33,
) -> Dict[str, Any]:
    """Evaluate Phase 1 Classical CV pipeline on identical held-out DeepPCB splits."""
    cfg = get_config()
    pipeline = BarePCBInspectionPipeline(config=cfg.bare_pcb)
    items = _load_split_items(manifest, split_name, unseen_only=unseen_only)

    all_gt_boxes, all_gt_cls = [], []
    all_pred_boxes, all_pred_cls = [], []
    latencies: List[float] = []
    normal_fp_boards = 0

    for idx, rec in enumerate(items):
        ref = cv2.imread(rec["template_image"])
        test = cv2.imread(rec["test_image"])
        gt_b, gt_c = _load_gt_boxes_canonical(Path(rec["source_annotation"]))

        t0 = time.perf_counter()
        res = pipeline.inspect(reference_bgr=ref, test_bgr=test, inspection_id=f"EVAL-CV-{rec['sample_id']}")
        latencies.append((time.perf_counter() - t0) * 1000.0)

        all_gt_boxes.append(gt_b)
        all_gt_cls.append(gt_c)
        all_pred_boxes.append([d.bbox for d in res.defects])
        all_pred_cls.append([PHASE1_TO_CANONICAL_NAME.get(d.class_name, d.class_name) for d in res.defects])

        # Normal vs normal check on subset for FPR verification
        if idx < min(50, len(items)):
            res_norm = pipeline.inspect(reference_bgr=ref, test_bgr=ref.copy(), inspection_id=f"EVAL-CV-NORM-{rec['sample_id']}")
            if res_norm.total_defects > 0:
                normal_fp_boards += 1

    pr_metrics = _compute_class_aware_pr(
        all_gt_boxes, all_gt_cls, all_pred_boxes, all_pred_cls, YOLO_CLASS_NAMES, iou_threshold=iou_threshold_eval
    )
    mean_ms = float(np.mean(latencies))
    med_ms = float(np.median(latencies))
    return {
        "model_name": "Phase1_Classical_CV",
        "split": f"{split_name}{'_unseen_groups' if unseen_only else ''}",
        "num_images": len(items),
        "device": "CPU (OpenCV)",
        "latency": {
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(med_ms, 2),
            "p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "fps_mean": round(1000.0 / max(1e-3, mean_ms), 1),
            "fps_median": round(1000.0 / max(1e-3, med_ms), 1),
        },
        "normal_pair_fpr_50_boards": round(normal_fp_boards / max(1, min(50, len(items))), 4),
        "detection_metrics": pr_metrics,
    }


def evaluate_patchcore_model(
    artifact_dir: Path,
    manifest: Dict[str, Any],
    split_name: str = "test",
    unseen_only: bool = False,
) -> Dict[str, Any]:
    """Evaluate PatchCore image-level AUROC, operating PR/FPR, and GT-box localization proxy."""
    import torch
    detector = PatchCoreAnomalyDetector(artifact_dir, device="auto")
    items = _load_split_items(manifest, split_name, unseen_only=unseen_only)

    y_true: List[int] = []
    y_scores: List[float] = []
    gt_box_hit_ratios: List[float] = []
    peak_in_gt_hits = 0
    total_defective = 0
    imgs_for_timing: List[np.ndarray] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for rec in items:
        tmpl = cv2.imread(rec["template_image"])
        test = cv2.imread(rec["test_image"])
        imgs_for_timing.append(test)

        r_norm = detector.predict(tmpl, render_vis=False)
        y_true.append(0)
        y_scores.append(r_norm.anomaly_score)

        r_def = detector.predict(test, render_vis=False)
        y_true.append(1)
        y_scores.append(r_def.anomaly_score)
        total_defective += 1

        # Localization quality proxy: does max anomaly peak or top-anomaly region hit any GT defect box?
        gt_boxes, _ = _load_gt_boxes_canonical(Path(rec["source_annotation"]))
        px, py = r_def.max_patch_coords
        # Allow 16px patch receptive radius around peak
        peak_hit = any((bx1 - 16) <= px <= (bx2 + 16) and (by1 - 16) <= py <= (by2 + 16) for bx1, by1, bx2, by2 in gt_boxes)
        if peak_hit:
            peak_in_gt_hits += 1

        amap = r_def.anomaly_map
        mask = np.zeros(amap.shape[:2], dtype=bool)
        for bx1, by1, bx2, by2 in gt_boxes:
            mask[max(0, by1):min(amap.shape[0], by2), max(0, bx1):min(amap.shape[1], bx2)] = True
        if mask.any() and (~mask).any():
            gt_mean = float(np.mean(amap[mask]))
            bg_mean = float(np.mean(amap[~mask]))
            gt_box_hit_ratios.append(gt_mean / max(1e-6, bg_mean))

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    lat = _benchmark_latency_ms(lambda im: detector.predict(im, render_vis=False), imgs_for_timing[:100])

    auroc = float(roc_auc_score(y_true, y_scores))
    preds = (np.asarray(y_scores) >= detector.threshold).astype(int)
    y_arr = np.asarray(y_true, dtype=int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_arr, preds, average="binary", zero_division=0)
    tn = int(np.sum((y_arr == 0) & (preds == 0)))
    fp = int(np.sum((y_arr == 0) & (preds == 1)))
    tp = int(np.sum((y_arr == 1) & (preds == 1)))
    fn = int(np.sum((y_arr == 1) & (preds == 0)))
    fpr = fp / max(1, tn + fp)
    specificity = tn / max(1, tn + fp)
    sensitivity = tp / max(1, tp + fn)
    bank_mb = round((artifact_dir / detector.metadata.checkpoint_file).stat().st_size / (1024 * 1024), 2)

    return {
        "model_name": detector.metadata.model_name,
        "split": f"{split_name}{'_unseen_groups' if unseen_only else ''}",
        "num_normal_images": len(items),
        "num_defective_images": len(items),
        "device": detector.device,
        "threshold": detector.threshold,
        "image_auroc": round(auroc, 4),
        "sensitivity_at_threshold": round(float(sensitivity), 4),
        "specificity_at_threshold": round(float(specificity), 4),
        "precision_at_threshold": round(float(prec), 4),
        "recall_at_threshold": round(float(rec), 4),
        "f1_at_threshold": round(float(f1), 4),
        "normal_board_fpr": round(float(fpr), 4),
        "confusion_counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "localization_proxy": {
            "peak_near_gt_box_rate": round(peak_in_gt_hits / max(1, total_defective), 4),
            "mean_gt_to_bg_anomaly_ratio": round(float(np.mean(gt_box_hit_ratios)) if gt_box_hit_ratios else 0.0, 3),
            "pixel_auroc": None,
            "aupro": None,
            "reason_no_pixel_metrics": "DeepPCB provides axis-aligned bounding boxes only (no pixel segmentation masks).",
        },
        "memory_bank_file_mb": bank_mb,
        "peak_infer_vram_mb": peak_vram,
        "latency": lat,
    }


def evaluate_hybrid_mode(
    manifest: Dict[str, Any],
    split_name: str = "test",
    max_samples: Optional[int] = None,
    iou_threshold_eval: float = 0.33,
) -> Dict[str, Any]:
    """Evaluate integrated Hybrid Bare PCB router on held-out pairs."""
    router = BarePCBRouter()
    items = _load_split_items(manifest, split_name)
    if max_samples is not None:
        items = items[: int(max_samples)]

    all_gt_boxes, all_gt_cls = [], []
    all_pred_boxes, all_pred_cls = [], []
    latencies: List[float] = []
    decisions = {"PASS": 0, "FAIL": 0, "REVIEW": 0}
    normal_decisions = {"PASS": 0, "FAIL": 0, "REVIEW": 0}
    corroborated_total = 0
    total_detected = 0

    for idx, rec in enumerate(items):
        ref = cv2.imread(rec["template_image"])
        test = cv2.imread(rec["test_image"])
        gt_b, gt_c = _load_gt_boxes_canonical(Path(rec["source_annotation"]))

        try:
            verdict = router.inspect(
                mode="Hybrid",
                test_bgr=test,
                reference_bgr=ref,
                inspection_id=f"EVAL-HYB-{rec['sample_id']}",
            )
            decisions[verdict.decision] = decisions.get(verdict.decision, 0) + 1
            latencies.append(verdict.processing_time_ms)
            corroborated_total += int(verdict.quality_metrics.get("corroborated_defects", 0))
            total_detected += len(verdict.defects)

            all_gt_boxes.append(gt_b)
            all_gt_cls.append(gt_c)
            all_pred_boxes.append([d.bounding_box for d in verdict.defects])
            all_pred_cls.append([d.category for d in verdict.defects])
        except ValueError:
            decisions["REVIEW"] = decisions.get("REVIEW", 0) + 1
            all_gt_boxes.append(gt_b)
            all_gt_cls.append(gt_c)
            all_pred_boxes.append([])
            all_pred_cls.append([])

        if idx < min(50, len(items)):
            try:
                v_norm = router.inspect(
                    mode="Hybrid",
                    test_bgr=ref.copy(),
                    reference_bgr=ref,
                    inspection_id=f"EVAL-HYB-NORM-{rec['sample_id']}",
                )
                normal_decisions[v_norm.decision] = normal_decisions.get(v_norm.decision, 0) + 1
            except ValueError:
                normal_decisions["REVIEW"] = normal_decisions.get("REVIEW", 0) + 1

    pr_metrics = _compute_class_aware_pr(
        all_gt_boxes, all_gt_cls, all_pred_boxes, all_pred_cls, YOLO_CLASS_NAMES, iou_threshold=iou_threshold_eval
    )
    mean_ms = float(np.mean(latencies))
    med_ms = float(np.median(latencies))
    return {
        "mode": "Hybrid",
        "split": split_name,
        "num_defective_boards": len(items),
        "defective_board_decisions": decisions,
        "normal_50_board_decisions": normal_decisions,
        "corroborated_defects": corroborated_total,
        "total_unique_defects_reported": total_detected,
        "latency": {
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(med_ms, 2),
            "p95_ms": round(float(np.percentile(latencies, 95)), 2),
            "fps_mean": round(1000.0 / max(1e-3, mean_ms), 1),
        },
        "detection_metrics": pr_metrics,
    }
