"""Bare PCB Multi-Model Router (Classical CV, YOLO11, PatchCore, Hybrid)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml

from app.acquisition.validator import ImageValidator
from app.config import MasterConfig, get_config
from app.inspection.bare_pcb.pipeline import BarePCBInspectionPipeline, BarePCBInspectionResult
from app.inspection.decision_engine import (
    StandardizedDefectItem,
    StandardizedInspectionVerdict,
    UnifiedDecisionEngine,
)
from app.models.metadata import validate_artifact_integrity
from app.models.patchcore_detector import PatchCoreAnomalyDetector, PatchCoreInferenceResult
from app.models.yolo_detector import YOLO11DefectDetector, YOLODetection, YOLOInferenceResult
from app.training.dataset_prep import YOLO_TO_PHASE1_NAME


PHASE1_TO_CANONICAL_NAME: Dict[str, str] = {
    "open": "open",
    "short": "short",
    "mousebite": "mouse_bite",
    "spur": "spur",
    "pin-hole": "pin_hole",
    "copper": "spurious_copper",
}


def compute_box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


def _center_contained(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _boxes_correspond(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
    iou_thresh: float = 0.25,
    allow_center_containment: bool = True,
) -> Tuple[bool, float]:
    iou = compute_box_iou(a, b)
    if iou >= iou_thresh:
        return True, iou
    if allow_center_containment and iou >= 0.05:
        if _center_contained(a, b) or _center_contained(b, a):
            return True, iou
    return False, iou


def correlate_hybrid_detections(
    classical_result: Optional[BarePCBInspectionResult],
    yolo_result: Optional[YOLOInferenceResult],
    patchcore_result: Optional[PatchCoreInferenceResult],
    match_iou_threshold: float = 0.25,
    allow_center_containment: bool = True,
    yolo_uncorroborated_min_conf: float = 0.55,
    cv_only_patchcore_promote_ratio: float = 1.15,
) -> List[StandardizedDefectItem]:
    """Correlate Classical CV, YOLO11, and PatchCore outputs without double-counting."""
    yolo_dets = list(yolo_result.detections) if yolo_result is not None else []
    cv_dets = list(classical_result.defects) if classical_result is not None else []
    cv_aligned_ok = (
        classical_result is not None
        and bool(classical_result.registration_info.get("is_aligned", True))
    )

    amap = patchcore_result.anomaly_map if patchcore_result is not None else None
    pc_thresh = float(patchcore_result.threshold) if patchcore_result is not None else None

    def _local_pc_evidence(box: Tuple[int, int, int, int]) -> Dict[str, Any]:
        if amap is None or pc_thresh is None:
            return {}
        h, w = amap.shape[:2]
        x1 = max(0, min(w - 1, box[0]))
        y1 = max(0, min(h - 1, box[1]))
        x2 = max(x1 + 1, min(w, box[2]))
        y2 = max(y1 + 1, min(h, box[3]))
        patch = amap[y1:y2, x1:x2]
        local_max = float(np.max(patch))
        local_mean = float(np.mean(patch))
        return {
            "patchcore_local_max": round(local_max, 5),
            "patchcore_local_mean": round(local_mean, 5),
            "patchcore_local_ratio": round(local_max / max(1e-6, pc_thresh), 3),
        }

    matched_cv_indices: set[int] = set()
    items: List[StandardizedDefectItem] = []
    next_id = 1

    # 1. Start with YOLO11 detections and absorb all overlapping Classical CV fragments
    for ydet in yolo_dets:
        overlapping_cv: List[Tuple[int, float]] = []
        for idx, cdet in enumerate(cv_dets):
            ok, iou = _boxes_correspond(
                ydet.bbox,
                cdet.bbox,
                iou_thresh=match_iou_threshold,
                allow_center_containment=allow_center_containment,
            )
            if ok:
                overlapping_cv.append((idx, iou))

        overlapping_cv.sort(key=lambda pair: pair[1], reverse=True)
        # When aligned Classical CV found no overlapping difference, filter borderline YOLO alerts
        if cv_aligned_ok and not overlapping_cv and ydet.confidence < yolo_uncorroborated_min_conf:
            continue

        pc_ev = _local_pc_evidence(ydet.bbox)
        sources = [ydet.source_model]
        evidence: Dict[str, Any] = {
            "yolo_class": ydet.class_name,
            "yolo_confidence": round(ydet.confidence, 4),
            "yolo_bbox": list(ydet.bbox),
            **pc_ev,
        }

        if overlapping_cv:
            for c_idx, _ in overlapping_cv:
                matched_cv_indices.add(c_idx)
            best_cv_idx, best_iou = overlapping_cv[0]
            cdet = cv_dets[best_cv_idx]
            sources.append("Classical CV")
            evidence.update(
                {
                    "classical_class": cdet.class_name,
                    "classical_confidence": round(cdet.confidence, 4),
                    "classical_bbox": list(cdet.bbox),
                    "match_iou": round(best_iou, 3),
                    "classical_fragments_merged": len(overlapping_cv),
                }
            )
            rule = f"Corroborated: {ydet.source_model} + Classical CV (IoU={best_iou:.2f})"
            details = (
                f"YOLO={ydet.class_name}({ydet.confidence:.2f}), "
                f"CV={cdet.class_name}({cdet.confidence:.2f})"
            )
        else:
            rule = f"Single-Source: {ydet.source_model}"
            details = f"YOLO={ydet.class_name}({ydet.confidence:.2f})"

        if pc_ev.get("patchcore_local_ratio", 0.0) >= 0.85:
            sources.append("PatchCore")
            details += f", PatchCoreRatio={pc_ev['patchcore_local_ratio']:.2f}x"

        severity = "CRITICAL" if ydet.class_name in UnifiedDecisionEngine.CRITICAL_DEFECTS else "MAJOR"
        items.append(
            StandardizedDefectItem(
                id=next_id,
                category=ydet.class_name,
                severity=severity,
                bounding_box=ydet.bbox,
                centroid=ydet.centroid,
                area=ydet.area,
                confidence=ydet.confidence,
                rule_applied=rule,
                details=details,
                source_models=sources,
                evidence=evidence,
            )
        )
        next_id += 1

    # 2. Retain unmatched Classical CV detections ONLY when corroborated by strong PatchCore
    #    evidence (or when YOLO is absent), preventing ORB sub-pixel edge-jitter FPs.
    for idx, cdet in enumerate(cv_dets):
        if idx in matched_cv_indices:
            continue
        pc_ev = _local_pc_evidence(cdet.bbox)
        has_pc_support = pc_ev.get("patchcore_local_ratio", 0.0) >= cv_only_patchcore_promote_ratio
        if yolo_result is not None and not has_pc_support:
            continue
        canon_cat = PHASE1_TO_CANONICAL_NAME.get(cdet.class_name, cdet.class_name)
        sources = ["Classical CV"]
        details = f"CV={cdet.class_name}({cdet.confidence:.2f})"
        if pc_ev.get("patchcore_local_ratio", 0.0) >= 0.85:
            sources.append("PatchCore")
            details += f", PatchCoreRatio={pc_ev['patchcore_local_ratio']:.2f}x"

        severity = "CRITICAL" if canon_cat in UnifiedDecisionEngine.CRITICAL_DEFECTS else "MAJOR"
        items.append(
            StandardizedDefectItem(
                id=next_id,
                category=canon_cat,
                severity=severity,
                bounding_box=cdet.bbox,
                centroid=cdet.centroid,
                area=cdet.area,
                confidence=cdet.confidence,
                rule_applied=f"Classical CV ({cdet.rule_applied})",
                details=details,
                source_models=sources,
                evidence={
                    "classical_class": cdet.class_name,
                    "classical_confidence": round(cdet.confidence, 4),
                    "classical_bbox": list(cdet.bbox),
                    **pc_ev,
                },
            )
        )
        next_id += 1

    return items


def draw_hybrid_overlay(
    image_bgr: np.ndarray,
    defects: List[StandardizedDefectItem],
) -> np.ndarray:
    """Render correlated Hybrid detections showing class and corroboration sources."""
    vis = image_bgr.copy()
    for d in defects:
        x1, y1, x2, y2 = d.bounding_box
        corroborated = len(d.source_models) >= 2
        col = (0, 0, 255) if corroborated else (0, 165, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        src_tag = "+".join(
            "YOLO" if "YOLO" in s else ("CV" if "Classical" in s else "PC")
            for s in d.source_models
        )
        label = f"{d.category} [{src_tag}] ({d.confidence:.2f})"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - lh - 6)), (x1 + lw + 4, y1), col, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 2, max(lh + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


@dataclass
class ModelReadinessStatus:
    """Readiness diagnostics for Phase 2 AI models."""

    yolo_ready: bool
    yolo_message: str
    yolo_artifact_dir: str
    patchcore_ready: bool
    patchcore_message: str
    patchcore_artifact_dir: str
    device_available: str


class BarePCBRouter:
    """Routes Bare PCB inspection across Classical CV, YOLO11, PatchCore, and Hybrid modes."""

    def __init__(
        self,
        master_config: Optional[MasterConfig] = None,
        routing_config_path: Path = Path("configs/phase2_routing.yaml"),
    ):
        self.master_config = master_config or get_config()
        self.routing_cfg = (
            yaml.safe_load(routing_config_path.read_text(encoding="utf-8"))
            if routing_config_path.exists()
            else {}
        )
        r_cfg = self.routing_cfg.get("routing", {})
        self.yolo_artifact_dir = Path(r_cfg.get("selected_yolo_artifact_dir", "artifacts/yolo11n_bare_pcb"))
        self.patchcore_artifact_dir = Path(r_cfg.get("patchcore_artifact_dir", "artifacts/patchcore_bare_pcb"))

        # Check selected_models.json override if present
        sel_manifest = Path(r_cfg.get("selected_models_manifest", "artifacts/selected_models.json"))
        if sel_manifest.exists():
            import json
            sel = json.loads(sel_manifest.read_text(encoding="utf-8"))
            if sel.get("yolo_artifact_dir"):
                self.yolo_artifact_dir = Path(sel["yolo_artifact_dir"])
            if sel.get("patchcore_artifact_dir"):
                self.patchcore_artifact_dir = Path(sel["patchcore_artifact_dir"])

        self.classical_pipeline = BarePCBInspectionPipeline(config=self.master_config.bare_pcb)
        self.decision_engine = UnifiedDecisionEngine(config=self.master_config.decision_engine)

        self._yolo_detector: Optional[YOLO11DefectDetector] = None
        self._patchcore_detector: Optional[PatchCoreAnomalyDetector] = None
        self._yolo_load_error: Optional[str] = None
        self._patchcore_load_error: Optional[str] = None

    def check_readiness(self) -> ModelReadinessStatus:
        """Validate model artifacts safely without forcing heavy downloads."""
        import torch
        dev = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"

        yolo_ok, yolo_msg = False, "Not checked"
        try:
            meta = validate_artifact_integrity(self.yolo_artifact_dir, verify_hash=False)
            yolo_ok = True
            yolo_msg = f"Ready ({meta.model_name}, mAP50={meta.metrics.get('val_map50', 'N/A')})"
        except Exception as exc:
            yolo_msg = f"Unavailable: {exc}"

        pc_ok, pc_msg = False, "Not checked"
        try:
            meta = validate_artifact_integrity(self.patchcore_artifact_dir, verify_hash=False)
            pc_ok = True
            auroc = meta.metrics.get("selected_coreset_benchmark", {}).get("val_image_auroc", "N/A")
            pc_msg = f"Ready ({meta.model_name}, val AUROC={auroc})"
        except Exception as exc:
            pc_msg = f"Unavailable: {exc}"

        return ModelReadinessStatus(
            yolo_ready=yolo_ok,
            yolo_message=yolo_msg,
            yolo_artifact_dir=str(self.yolo_artifact_dir),
            patchcore_ready=pc_ok,
            patchcore_message=pc_msg,
            patchcore_artifact_dir=str(self.patchcore_artifact_dir),
            device_available=dev,
        )

    def get_yolo(self, conf_threshold: Optional[float] = None) -> YOLO11DefectDetector:
        if self._yolo_detector is None:
            self._yolo_detector = YOLO11DefectDetector(self.yolo_artifact_dir, device="auto")
        if conf_threshold is not None:
            self._yolo_detector.conf_threshold = float(conf_threshold)
        return self._yolo_detector

    def get_patchcore(self, threshold_override: Optional[float] = None) -> PatchCoreAnomalyDetector:
        if self._patchcore_detector is None:
            self._patchcore_detector = PatchCoreAnomalyDetector(self.patchcore_artifact_dir, device="auto")
        if threshold_override is not None:
            self._patchcore_detector.threshold = float(threshold_override)
        return self._patchcore_detector

    def inspect(
        self,
        mode: str,
        test_bgr: np.ndarray,
        reference_bgr: Optional[np.ndarray] = None,
        inspection_id: Optional[str] = None,
        yolo_conf_threshold: Optional[float] = None,
        patchcore_threshold: Optional[float] = None,
    ) -> StandardizedInspectionVerdict:
        """Execute domain-aware Bare PCB inspection in the selected mode."""
        iid = inspection_id or f"INSP-BARE-{int(time.time() * 1000)}"
        ts = datetime.now(timezone.utc).isoformat()

        val_test = ImageValidator.validate_image_array(test_bgr, label="Test PCB")
        if not val_test.is_valid:
            raise ValueError(val_test.message)

        if mode == "Classical CV":
            if reference_bgr is None:
                raise ValueError("Classical CV mode requires a Golden Reference template image.")
            val_ref = ImageValidator.validate_image_array(reference_bgr, label="Reference PCB")
            if not val_ref.is_valid:
                raise ValueError(val_ref.message)
            raw_res = self.classical_pipeline.inspect(reference_bgr=reference_bgr, test_bgr=test_bgr, inspection_id=iid)
            verdict = self.decision_engine.arbitrate_bare_pcb(raw_res)
            verdict.inspection_mode = "Classical CV"
            verdict.execution_device = "CPU (OpenCV)"
            return verdict

        if mode == "YOLO11":
            detector = self.get_yolo(conf_threshold=yolo_conf_threshold)
            yolo_res = detector.predict(test_bgr, conf_threshold=yolo_conf_threshold, render_vis=True)
            rules = self.routing_cfg.get("decision_rules", {})
            return self.decision_engine.arbitrate_bare_pcb_yolo(
                inspection_id=iid,
                timestamp=ts,
                yolo_result=yolo_res,
                test_bgr=test_bgr,
                reference_bgr=reference_bgr,
                high_conf_threshold=float(rules.get("yolo_high_confidence_threshold", 0.45)),
                quality_ok=val_test.is_valid,
                quality_message=val_test.message,
            )

        if mode == "PatchCore":
            detector = self.get_patchcore(threshold_override=patchcore_threshold)
            pc_res = detector.predict(test_bgr, threshold=patchcore_threshold, render_vis=True)
            rules = self.routing_cfg.get("decision_rules", {})
            return self.decision_engine.arbitrate_bare_pcb_patchcore(
                inspection_id=iid,
                timestamp=ts,
                patchcore_result=pc_res,
                test_bgr=test_bgr,
                reference_bgr=reference_bgr,
                strong_multiplier=float(rules.get("patchcore_strong_anomaly_multiplier", 1.25)),
                quality_ok=val_test.is_valid,
                quality_message=val_test.message,
            )

        if mode == "Hybrid":
            t0 = time.perf_counter()
            classical_res: Optional[BarePCBInspectionResult] = None
            if reference_bgr is not None:
                val_ref = ImageValidator.validate_image_array(reference_bgr, label="Reference PCB")
                if not val_ref.is_valid:
                    raise ValueError(val_ref.message)
                classical_res = self.classical_pipeline.inspect(
                    reference_bgr=reference_bgr,
                    test_bgr=test_bgr,
                    inspection_id=iid,
                )

            yolo_res = self.get_yolo(conf_threshold=yolo_conf_threshold).predict(
                test_bgr, conf_threshold=yolo_conf_threshold, render_vis=True
            )
            pc_res = self.get_patchcore(threshold_override=patchcore_threshold).predict(
                test_bgr, threshold=patchcore_threshold, render_vis=True
            )

            corr_cfg = self.routing_cfg.get("hybrid_correlation", {})
            correlated = correlate_hybrid_detections(
                classical_result=classical_res,
                yolo_result=yolo_res,
                patchcore_result=pc_res,
                match_iou_threshold=float(corr_cfg.get("match_iou_threshold", 0.25)),
                allow_center_containment=bool(corr_cfg.get("allow_center_containment_match", True)),
                yolo_uncorroborated_min_conf=float(corr_cfg.get("yolo_uncorroborated_min_conf", 0.55)),
                cv_only_patchcore_promote_ratio=float(corr_cfg.get("cv_only_patchcore_promote_ratio", 1.15)),
            )
            hybrid_vis = draw_hybrid_overlay(test_bgr, correlated)
            total_ms = (time.perf_counter() - t0) * 1000.0

            vis: Dict[str, np.ndarray] = {
                "original_test": test_bgr,
                "bbox_vis": hybrid_vis,
                "yolo_vis": yolo_res.annotated_image if yolo_res.annotated_image is not None else test_bgr,
                "patchcore_heatmap": pc_res.heatmap_vis,
            }
            if classical_res is not None:
                vis.update(
                    {
                        "original_reference": classical_res.original_reference,
                        "aligned_test": classical_res.aligned_test,
                        "difference_image": classical_res.difference_image,
                        "binary_mask": classical_res.binary_defect_mask,
                        "contour_vis": classical_res.contour_visualization,
                        "classical_bbox_vis": classical_res.bbox_visualization,
                    }
                )

            return self.decision_engine.arbitrate_bare_pcb_hybrid(
                inspection_id=iid,
                timestamp=ts,
                correlated_defects=correlated,
                classical_result=classical_res,
                yolo_result=yolo_res,
                patchcore_result=pc_res,
                total_latency_ms=total_ms,
                visualizations=vis,
                execution_device=yolo_res.device,
                routing_config=self.routing_cfg.get("decision_rules", {}),
                quality_ok=val_test.is_valid,
                quality_message=val_test.message,
            )

        raise ValueError(f"Unsupported Bare PCB inspection mode: {mode}")
