"""Unified Industrial AOI Inspection Decision Engine."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from app.config import DecisionEngineConfig
from app.inspection.bare_pcb.pipeline import BarePCBInspectionResult
from app.inspection.assembled_pcb.pipeline import PCBAInspectionResult


@dataclass
class StandardizedDefectItem:
    """Normalized defect record common across Bare PCB and PCBA domains."""
    id: int
    category: str              # e.g. "open", "short", "missing_component", "shifted_component"
    severity: str              # "CRITICAL", "MAJOR", "MINOR"
    bounding_box: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    area: float
    confidence: float
    rule_applied: str
    details: str
    source_models: List[str] = field(default_factory=lambda: ["Classical CV"])
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StandardizedInspectionVerdict:
    """Unified verdict container ready for UI rendering, audit logging, and MES reporting."""
    inspection_id: str
    timestamp: str
    inspection_type: str       # "Bare PCB Fabrication" or "Assembled PCB (PCBA)"
    decision: str              # "PASS", "FAIL", "REVIEW"
    decision_reason: str
    total_defect_count: int
    defect_summary: Dict[str, int] = field(default_factory=dict)
    defects: List[StandardizedDefectItem] = field(default_factory=list)
    processing_time_ms: float = 0.0
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    algorithm_info: Dict[str, Any] = field(default_factory=dict)
    visualizations: Dict[str, np.ndarray] = field(default_factory=dict)
    inspection_mode: str = "Classical CV"
    anomaly_score: Optional[float] = None
    anomaly_threshold: Optional[float] = None
    execution_device: str = "CPU"
    model_info: Dict[str, Any] = field(default_factory=dict)


class UnifiedDecisionEngine:
    """Industrial decision arbiter enforcing safety, confidence, and quality criteria."""

    CRITICAL_DEFECTS = {"open", "short", "MISSING", "missing_component"}

    def __init__(self, config: Optional[DecisionEngineConfig] = None):
        self.config = config or DecisionEngineConfig()

    def arbitrate_bare_pcb(
        self,
        raw_result: BarePCBInspectionResult,
        input_image_id: str = "bare_pcb"
    ) -> StandardizedInspectionVerdict:
        """Evaluate Bare PCB inspection output against industrial manufacturing criteria."""
        standardized_defects: List[StandardizedDefectItem] = []
        reg_info = raw_result.registration_info
        inlier_ratio = float(reg_info.get("inlier_ratio", 1.0))
        align_error = float(reg_info.get("error_px", 0.0))

        # 1. Quality & Confidence Pre-Check
        if not reg_info.get("is_aligned", True):
            decision = "REVIEW"
            reason = f"Image registration was uncertain: {reg_info.get('message', 'Poor alignment')}"
        elif inlier_ratio < self.config.min_registration_inlier_ratio:
            decision = "REVIEW"
            reason = f"Registration inlier ratio {inlier_ratio:.2f} is below minimum acceptable threshold {self.config.min_registration_inlier_ratio:.2f}."
        elif align_error > self.config.max_alignment_error_px:
            decision = "REVIEW"
            reason = f"Alignment residual error {align_error:.1f}px exceeds tolerance limit of {self.config.max_alignment_error_px}px."
        else:
            # 2. Defect Severity & Classification
            for d in raw_result.defects:
                severity = "CRITICAL" if d.class_name in self.CRITICAL_DEFECTS else "MAJOR"
                standardized_defects.append(
                    StandardizedDefectItem(
                        id=d.defect_id,
                        category=d.class_name,
                        severity=severity,
                        bounding_box=d.bbox,
                        centroid=d.centroid,
                        area=d.area,
                        confidence=d.confidence,
                        rule_applied=d.rule_applied,
                        details=f"Polarity: {d.polarity}, Area: {d.area}px, Conf: {d.confidence:.2f}"
                    )
                )

            if len(standardized_defects) > 0:
                decision = "FAIL"
                crit_count = sum(1 for d in standardized_defects if d.severity == "CRITICAL")
                reason = f"Detected {len(standardized_defects)} manufacturing defect(s) ({crit_count} critical: open/short)."
            else:
                decision = "PASS"
                reason = "All bare copper traces and dielectric spaces conform to reference template."

        return StandardizedInspectionVerdict(
            inspection_id=raw_result.inspection_id,
            timestamp=raw_result.timestamp,
            inspection_type="Bare PCB Fabrication",
            decision=decision,
            decision_reason=reason,
            total_defect_count=len(standardized_defects),
            defect_summary=raw_result.defect_counts_by_type,
            defects=standardized_defects,
            processing_time_ms=raw_result.processing_time_ms,
            quality_metrics={
                "registration_inliers": inlier_ratio,
                "alignment_error_px": align_error,
                "subtractive_pixel_diff": raw_result.binary_defect_mask.sum() / 255 if raw_result.binary_defect_mask is not None else 0
            },
            algorithm_info={
                "pipeline": "BarePCBInspectionPipeline",
                "method": "Classical Dual-Polarity Subtraction + Connected Components + Morphology",
                "rules": "OpenCV Morphological & Topological Rules (DeepPCB Spec)"
            },
            visualizations={
                "original_reference": raw_result.original_reference,
                "original_test": raw_result.original_test,
                "aligned_test": raw_result.aligned_test,
                "difference_image": raw_result.difference_image,
                "binary_mask": raw_result.binary_defect_mask,
                "contour_vis": raw_result.contour_visualization,
                "bbox_vis": raw_result.bbox_visualization
            }
        )

    def arbitrate_pcba(
        self,
        raw_result: PCBAInspectionResult,
        input_image_id: str = "pcba"
    ) -> StandardizedInspectionVerdict:
        """Evaluate Assembled PCBA inspection output against industrial placement criteria."""
        standardized_defects: List[StandardizedDefectItem] = []
        reg_info = raw_result.registration_info
        inlier_ratio = float(reg_info.get("inlier_ratio", 1.0))
        align_error = float(reg_info.get("error_px", 0.0))

        # 1. Quality & Confidence Pre-Check
        if not reg_info.get("is_aligned", True):
            decision = "REVIEW"
            reason = f"Macro board alignment uncertain: {reg_info.get('message', 'Alignment issue')}"
        elif inlier_ratio < self.config.min_registration_inlier_ratio:
            decision = "REVIEW"
            reason = f"Registration inlier ratio {inlier_ratio:.2f} is below minimum threshold."
        else:
            # 2. Extract Anomalies
            for idx, c in enumerate(raw_result.component_results, 1):
                if c.status == "OK":
                    continue
                severity = "CRITICAL" if c.status == "MISSING" else ("MAJOR" if c.status == "ROTATED" else "MINOR")
                standardized_defects.append(
                    StandardizedDefectItem(
                        id=idx,
                        category=f"{c.status.lower()}_component",
                        severity=severity,
                        bounding_box=c.detected_bbox if c.status != "MISSING" else c.nominal_bbox,
                        centroid=((c.nominal_bbox[0]+c.nominal_bbox[2])/2.0, (c.nominal_bbox[1]+c.nominal_bbox[3])/2.0),
                        area=float((c.nominal_bbox[2]-c.nominal_bbox[0]) * (c.nominal_bbox[3]-c.nominal_bbox[1])),
                        confidence=c.confidence,
                        rule_applied=f"SMT Placement Check: {c.status}",
                        details=c.anomaly_details
                    )
                )

            if raw_result.anomaly_counts_by_type.get("REVIEW", 0) > (0.2 * max(1, raw_result.total_components_inspected)):
                decision = "REVIEW"
                reason = "Over 20% of component regions require manual engineering review."
            elif len(standardized_defects) > 0:
                decision = "FAIL"
                crit = sum(1 for d in standardized_defects if d.severity == "CRITICAL")
                reason = f"Found {len(standardized_defects)} placement anomalie(s) ({crit} missing parts)."
            else:
                decision = "PASS"
                reason = f"All {raw_result.total_components_inspected} components verified present and within nominal SMT tolerances."

        return StandardizedInspectionVerdict(
            inspection_id=raw_result.inspection_id,
            timestamp=raw_result.timestamp,
            inspection_type="Assembled PCB (PCBA)",
            decision=decision,
            decision_reason=reason,
            total_defect_count=len(standardized_defects),
            defect_summary=raw_result.anomaly_counts_by_type,
            defects=standardized_defects,
            processing_time_ms=raw_result.processing_time_ms,
            quality_metrics={
                "registration_inliers": inlier_ratio,
                "alignment_error_px": align_error,
                "total_components": raw_result.total_components_inspected
            },
            algorithm_info={
                "pipeline": "PCBAInspectionPipeline",
                "method": "Board Homography + Normalized Cross-Correlation + Moment Orientation",
                "rules": "SMT Component Placement Spec (Missing, Shift, Rotation)"
            },
            visualizations={
                "original_reference": raw_result.original_reference,
                "original_test": raw_result.original_test,
                "aligned_test": raw_result.aligned_test,
                "difference_image": raw_result.difference_image,
                "component_regions": raw_result.component_region_vis,
                "bbox_vis": raw_result.bbox_visualization
            }
        )

    def arbitrate_bare_pcb_yolo(
        self,
        inspection_id: str,
        timestamp: str,
        yolo_result: Any,
        test_bgr: np.ndarray,
        reference_bgr: Optional[np.ndarray] = None,
        high_conf_threshold: float = 0.45,
        quality_ok: bool = True,
        quality_message: str = "OK",
    ) -> StandardizedInspectionVerdict:
        """Arbitrate standalone YOLO11 bare PCB inspection results."""
        standardized_defects: List[StandardizedDefectItem] = []
        for d in yolo_result.detections:
            severity = "CRITICAL" if d.class_name in self.CRITICAL_DEFECTS else "MAJOR"
            standardized_defects.append(
                StandardizedDefectItem(
                    id=d.detection_id,
                    category=d.class_name,
                    severity=severity,
                    bounding_box=d.bbox,
                    centroid=d.centroid,
                    area=d.area,
                    confidence=d.confidence,
                    rule_applied=f"{yolo_result.model_name} Supervised Detection",
                    details=f"Source: {d.source_model}, Conf: {d.confidence:.3f}, Area: {d.area:.0f}px",
                    source_models=[d.source_model],
                    evidence={"yolo_class": d.class_name, "yolo_confidence": round(d.confidence, 4)},
                )
            )

        if not quality_ok:
            decision = "REVIEW"
            reason = f"Input validation/quality warning: {quality_message}"
        elif standardized_defects:
            max_conf = max(d.confidence for d in standardized_defects)
            if max_conf < high_conf_threshold:
                decision = "REVIEW"
                reason = (
                    f"Detected {len(standardized_defects)} candidate defect(s), but max YOLO11 "
                    f"confidence ({max_conf:.2f}) is below high-confidence threshold ({high_conf_threshold:.2f})."
                )
            else:
                crit = sum(1 for d in standardized_defects if d.severity == "CRITICAL")
                decision = "FAIL"
                reason = f"YOLO11 detected {len(standardized_defects)} defect(s) ({crit} critical: open/short)."
        else:
            decision = "PASS"
            reason = "YOLO11 detected zero bare PCB defects above confidence threshold."

        vis = {"original_test": test_bgr, "bbox_vis": yolo_result.annotated_image}
        if reference_bgr is not None:
            vis["original_reference"] = reference_bgr

        return StandardizedInspectionVerdict(
            inspection_id=inspection_id,
            timestamp=timestamp,
            inspection_type="Bare PCB Fabrication",
            decision=decision,
            decision_reason=reason,
            total_defect_count=len(standardized_defects),
            defect_summary=dict(yolo_result.counts_by_class),
            defects=standardized_defects,
            processing_time_ms=yolo_result.inference_time_ms,
            quality_metrics={"input_quality_ok": quality_ok, "conf_threshold": yolo_result.conf_threshold},
            algorithm_info={
                "pipeline": "YOLO11DefectDetector",
                "method": "Supervised Single-Stage Object Detection (YOLO11)",
                "model_name": yolo_result.model_name,
            },
            visualizations=vis,
            inspection_mode="YOLO11",
            execution_device=yolo_result.device,
            model_info={"yolo_model": yolo_result.model_name, "conf_threshold": yolo_result.conf_threshold},
        )

    def arbitrate_bare_pcb_patchcore(
        self,
        inspection_id: str,
        timestamp: str,
        patchcore_result: Any,
        test_bgr: np.ndarray,
        reference_bgr: Optional[np.ndarray] = None,
        strong_multiplier: float = 1.25,
        quality_ok: bool = True,
        quality_message: str = "OK",
    ) -> StandardizedInspectionVerdict:
        """Arbitrate standalone PatchCore anomaly-detection results."""
        score = float(patchcore_result.anomaly_score)
        thresh = float(patchcore_result.threshold)
        ratio = score / max(1e-6, thresh)

        defects: List[StandardizedDefectItem] = []
        if not quality_ok:
            decision = "REVIEW"
            reason = f"Input validation/quality warning: {quality_message}"
        elif score >= thresh * strong_multiplier:
            decision = "FAIL"
            reason = (
                f"PatchCore detected a strong structural anomaly (score={score:.4f} >= "
                f"{strong_multiplier:.2f}x threshold={thresh:.4f})."
            )
        elif score >= thresh:
            decision = "REVIEW"
            reason = (
                f"PatchCore flagged anomalous region (score={score:.4f} >= threshold={thresh:.4f}); "
                "manual review recommended since PatchCore is class-agnostic."
            )
        else:
            decision = "PASS"
            reason = f"PatchCore anomaly score ({score:.4f}) is within nominal defect-free distribution (< {thresh:.4f})."

        if score >= thresh:
            px, py = patchcore_result.max_patch_coords
            h, w = test_bgr.shape[:2]
            box = (max(0, px - 24), max(0, py - 24), min(w, px + 24), min(h, py + 24))
            defects.append(
                StandardizedDefectItem(
                    id=1,
                    category="anomalous_region",
                    severity="MAJOR" if decision == "FAIL" else "MINOR",
                    bounding_box=box,
                    centroid=(float(px), float(py)),
                    area=float((box[2] - box[0]) * (box[3] - box[1])),
                    confidence=min(1.0, ratio / 2.0),
                    rule_applied="PatchCore Nearest-Neighbor Memory Bank Distance",
                    details=f"Image anomaly score={score:.4f}, threshold={thresh:.4f}, peak=({px},{py})",
                    source_models=["PatchCore"],
                    evidence={"patchcore_anomaly_score": score, "patchcore_threshold": thresh},
                )
            )

        vis = {"original_test": test_bgr, "patchcore_heatmap": patchcore_result.heatmap_vis}
        if reference_bgr is not None:
            vis["original_reference"] = reference_bgr

        return StandardizedInspectionVerdict(
            inspection_id=inspection_id,
            timestamp=timestamp,
            inspection_type="Bare PCB Fabrication",
            decision=decision,
            decision_reason=reason,
            total_defect_count=len(defects),
            defect_summary={"anomalous_region": len(defects)} if defects else {},
            defects=defects,
            processing_time_ms=patchcore_result.inference_time_ms,
            quality_metrics={"input_quality_ok": quality_ok, "anomaly_score_ratio": round(ratio, 4)},
            algorithm_info={
                "pipeline": "PatchCoreAnomalyDetector",
                "method": "Normal-Only WideResNet-50-2 Coreset Nearest-Neighbor Anomaly Detection",
                "model_name": patchcore_result.model_name,
            },
            visualizations=vis,
            inspection_mode="PatchCore",
            anomaly_score=score,
            anomaly_threshold=thresh,
            execution_device=patchcore_result.device,
            model_info={"patchcore_model": patchcore_result.model_name, "threshold": thresh},
        )

    def arbitrate_bare_pcb_hybrid(
        self,
        inspection_id: str,
        timestamp: str,
        correlated_defects: List[StandardizedDefectItem],
        classical_result: Optional[BarePCBInspectionResult],
        yolo_result: Optional[Any],
        patchcore_result: Optional[Any],
        total_latency_ms: float,
        visualizations: Dict[str, np.ndarray],
        execution_device: str,
        routing_config: Optional[Dict[str, Any]] = None,
        quality_ok: bool = True,
        quality_message: str = "OK",
    ) -> StandardizedInspectionVerdict:
        """Arbitrate Hybrid Bare PCB verdict from correlated Classical CV + YOLO11 + PatchCore evidence."""
        rules = routing_config or {}
        high_conf = float(rules.get("yolo_high_confidence_threshold", 0.45))
        pc_strong_mult = float(rules.get("patchcore_strong_anomaly_multiplier", 1.25))

        reg_info = classical_result.registration_info if classical_result else {"is_aligned": True, "inlier_ratio": 1.0, "error_px": 0.0}
        inlier_ratio = float(reg_info.get("inlier_ratio", 1.0))
        align_error = float(reg_info.get("error_px", 0.0))

        pc_score = float(patchcore_result.anomaly_score) if patchcore_result is not None else None
        pc_thresh = float(patchcore_result.threshold) if patchcore_result is not None else None
        pc_anomalous = bool(patchcore_result.is_anomalous) if patchcore_result is not None else False

        defect_summary: Dict[str, int] = {}
        for d in correlated_defects:
            defect_summary[d.category] = defect_summary.get(d.category, 0) + 1

        corroborated_count = sum(1 for d in correlated_defects if len(d.source_models) >= 2)
        yolo_count = sum(1 for d in correlated_defects if any("YOLO" in s for s in d.source_models))
        classical_only_count = sum(1 for d in correlated_defects if d.source_models == ["Classical CV"])

        # Safety & alignment pre-checks: unreliable inputs must NEVER pass
        if not quality_ok:
            decision = "REVIEW"
            reason = f"Input validation/quality check failed: {quality_message}"
        elif classical_result is not None and not reg_info.get("is_aligned", True):
            decision = "REVIEW"
            reason = f"Classical registration uncertain ({reg_info.get('message', 'alignment failed')}); cannot certify PASS."
        elif classical_result is not None and inlier_ratio < self.config.min_registration_inlier_ratio:
            decision = "REVIEW"
            reason = f"Registration inlier ratio {inlier_ratio:.2f} < {self.config.min_registration_inlier_ratio:.2f}."
        elif classical_result is not None and align_error > self.config.max_alignment_error_px:
            decision = "REVIEW"
            reason = f"Alignment residual error {align_error:.1f}px > {self.config.max_alignment_error_px}px."
        elif correlated_defects:
            has_corroborated = corroborated_count > 0
            classical_zero_defects = (
                classical_result is not None
                and len(classical_result.defects) == 0
            )
            has_strong_yolo = any(
                any("YOLO" in s for s in d.source_models) and d.confidence >= high_conf
                for d in correlated_defects
            )
            has_patchcore_support = pc_anomalous and any(
                d.evidence.get("patchcore_local_ratio", 0.0) >= 0.85 for d in correlated_defects
            )
            zero_cv_y_dis = float(rules.get("hybrid_zero_cv_yolo_disagreement_conf", 0.70))
            zero_cv_pc_mult = float(rules.get("hybrid_zero_cv_patchcore_mult", 1.15))

            if classical_zero_defects:
                max_y_conf = max(
                    (d.confidence for d in correlated_defects if any("YOLO" in s for s in d.source_models)),
                    default=0.0,
                )
                pc_strong = pc_score is not None and pc_thresh is not None and pc_score >= pc_thresh * zero_cv_pc_mult
                if max_y_conf >= zero_cv_y_dis or pc_strong:
                    decision = "REVIEW"
                    reason = (
                        f"Strong AI disagreement (max YOLO={max_y_conf:.2f}, PatchCore={pc_score or 0.0:.3f}) "
                        "while aligned Classical reference subtraction found zero defects; held for REVIEW."
                    )
                else:
                    decision = "PASS"
                    reason = (
                        "Aligned Classical reference subtraction confirmed zero defects and no high-confidence "
                        "AI disagreement exceeded validation review thresholds."
                    )
            elif has_corroborated or (classical_result is None and has_strong_yolo) or (has_strong_yolo and has_patchcore_support):
                decision = "FAIL"
                crit = sum(1 for d in correlated_defects if d.severity == "CRITICAL")
                reason = (
                    f"Hybrid inspection confirmed {len(correlated_defects)} unique defect(s) "
                    f"({corroborated_count} multi-model corroborated, {crit} critical)."
                )
            else:
                decision = "REVIEW"
                reason = (
                    f"Uncorroborated or single-source detections ({len(correlated_defects)} total: "
                    f"{classical_only_count} Classical-only, {yolo_count} YOLO); engineering review required."
                )
        elif pc_anomalous and pc_score is not None and pc_thresh is not None:
            classical_zero_defects = classical_result is not None and len(classical_result.defects) == 0
            zero_cv_pc_mult = float(rules.get("hybrid_zero_cv_patchcore_mult", 1.15))
            if classical_zero_defects and pc_score < pc_thresh * zero_cv_pc_mult:
                decision = "PASS"
                reason = (
                    f"Aligned Classical subtraction confirmed zero defects and PatchCore score "
                    f"({pc_score:.4f}) is below reference-override review threshold ({pc_thresh * zero_cv_pc_mult:.4f})."
                )
            else:
                decision = "REVIEW"
                reason = (
                    f"PatchCore flagged potential anomaly (score={pc_score:.4f} >= {pc_thresh:.4f}) "
                    "without discrete defect localization; held for REVIEW."
                )
        else:
            decision = "PASS"
            reason = "Hybrid verification (Classical CV + YOLO11 + PatchCore) confirmed zero defects or anomalies."

        return StandardizedInspectionVerdict(
            inspection_id=inspection_id,
            timestamp=timestamp,
            inspection_type="Bare PCB Fabrication",
            decision=decision,
            decision_reason=reason,
            total_defect_count=len(correlated_defects),
            defect_summary=defect_summary,
            defects=correlated_defects,
            processing_time_ms=round(total_latency_ms, 2),
            quality_metrics={
                "registration_inliers": inlier_ratio,
                "alignment_error_px": align_error,
                "corroborated_defects": corroborated_count,
                "patchcore_anomaly_score": pc_score,
                "patchcore_threshold": pc_thresh,
            },
            algorithm_info={
                "pipeline": "BarePCBRouter (Hybrid)",
                "method": "Classical Dual-Polarity + YOLO11 Detection + PatchCore Normal-Only Anomaly",
                "correlation": "IoU + Center-Containment Deduplication with Local Heatmap Evidence",
            },
            visualizations=visualizations,
            inspection_mode="Hybrid",
            anomaly_score=pc_score,
            anomaly_threshold=pc_thresh,
            execution_device=execution_device,
            model_info={
                "yolo_model": yolo_result.model_name if yolo_result else None,
                "patchcore_model": patchcore_result.model_name if patchcore_result else None,
                "classical_enabled": classical_result is not None,
            },
        )
