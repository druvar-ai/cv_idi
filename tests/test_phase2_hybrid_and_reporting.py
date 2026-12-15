"""Unit Tests for Phase 2 Hybrid Correlation, Decision Engine, Reporting, History & Fallback."""

import json
from pathlib import Path
import numpy as np
import pytest

from app.inference.bare_pcb_router import (
    BarePCBRouter,
    compute_box_iou,
    correlate_hybrid_detections,
)
from app.inspection.bare_pcb.classifier import ClassifiedDefect
from app.inspection.bare_pcb.pipeline import BarePCBInspectionResult
from app.inspection.decision_engine import UnifiedDecisionEngine
from app.models.patchcore_detector import PatchCoreInferenceResult
from app.models.yolo_detector import YOLODetection, YOLOInferenceResult
from app.reporting.csv_reporter import CSVReporter
from app.reporting.json_reporter import JSONReporter
from app.reporting.pdf_reporter import PDFReporter
from app.storage.history_manager import HistoryManager


def _make_sample_outputs():
    cv_res = BarePCBInspectionResult(
        inspection_id="TEST-HYB-01",
        timestamp="2026-12-15T15:00:00Z",
        decision="FAIL",
        total_defects=2,
        defect_counts_by_type={"open": 1, "spur": 1},
        defects=[
            ClassifiedDefect(1, 1, "open", (100, 100, 140, 140), (120.0, 120.0), 300.0, 0.85, "Rule-1", "deficit"),
            ClassifiedDefect(2, 4, "spur", (300, 300, 330, 330), (315.0, 315.0), 150.0, 0.86, "Rule-4", "excess"),
        ],
        registration_info={"is_aligned": True, "inlier_ratio": 0.92, "error_px": 0.8},
    )
    yolo_res = YOLOInferenceResult(
        model_name="yolo11n_bare_pcb",
        device="cpu",
        detections=[
            YOLODetection(1, 0, "open", (104, 102, 138, 138), (121.0, 120.0), 1224.0, 0.91, "yolo11n_bare_pcb"),
            YOLODetection(2, 2, "mouse_bite", (450, 450, 480, 480), (465.0, 465.0), 900.0, 0.82, "yolo11n_bare_pcb"),
        ],
        counts_by_class={"open": 1, "mouse_bite": 1},
        inference_time_ms=12.5,
    )
    amap = np.full((640, 640), 0.15, dtype=np.float32)
    amap[95:145, 95:145] = 0.72  # Strong anomaly over the open defect
    amap[300:330, 300:330] = 0.65  # Strong anomaly corroborating CV spur
    pc_res = PatchCoreInferenceResult(
        model_name="patchcore_bare_pcb",
        device="cpu",
        anomaly_score=0.72,
        is_anomalous=True,
        threshold=0.50,
        anomaly_map=amap,
        heatmap_vis=np.zeros((640, 640, 3), dtype=np.uint8),
        inference_time_ms=25.0,
        patch_grid_shape=(40, 40),
        max_patch_coords=(120, 120),
    )
    return cv_res, yolo_res, pc_res


def test_hybrid_correlation_prevents_double_counting():
    cv_res, yolo_res, pc_res = _make_sample_outputs()
    # Add a low-confidence uncorroborated YOLO box (<0.55) and an uncorroborated CV jitter box
    yolo_res.detections.append(
        YOLODetection(3, 3, "spur", (520, 520, 540, 540), (530.0, 530.0), 400.0, 0.48, "yolo11n_bare_pcb")
    )
    cv_res.defects.append(
        ClassifiedDefect(3, 4, "spur", (560, 560, 580, 580), (570.0, 570.0), 80.0, 0.80, "Rule-4", "excess")
    )
    items = correlate_hybrid_detections(cv_res, yolo_res, pc_res, match_iou_threshold=0.25)
    # 1 overlapping open (merged!) + 1 high-conf yolo mouse_bite + 1 PC-corroborated CV spur = 3 unique defects
    # (low-conf uncorroborated YOLO 0.48 and uncorroborated CV jitter 80px are filtered)
    assert len(items) == 3
    open_item = next(d for d in items if d.category == "open")
    assert "yolo11n_bare_pcb" in open_item.source_models
    assert "Classical CV" in open_item.source_models
    assert "PatchCore" in open_item.source_models
    assert open_item.evidence["patchcore_local_ratio"] > 1.0


def test_missing_artifacts_readiness_graceful(tmp_path):
    cfg_p = tmp_path / "routing.yaml"
    cfg_p.write_text(
        f"routing:\n  selected_yolo_artifact_dir: '{(tmp_path / 'no_yolo').as_posix()}'\n"
        f"  patchcore_artifact_dir: '{(tmp_path / 'no_pc').as_posix()}'\n"
        f"  selected_models_manifest: '{(tmp_path / 'none.json').as_posix()}'\n",
        encoding="utf-8",
    )
    router = BarePCBRouter(routing_config_path=cfg_p)
    status = router.check_readiness()
    assert not status.yolo_ready
    assert not status.patchcore_ready
    assert "Unavailable" in status.yolo_message
    assert "Unavailable" in status.patchcore_message
    with pytest.raises(FileNotFoundError):
        router.get_yolo()
    with pytest.raises(FileNotFoundError):
        router.get_patchcore()


def test_hybrid_decision_engine_rules():
    engine = UnifiedDecisionEngine()
    cv_res, yolo_res, pc_res = _make_sample_outputs()
    items = correlate_hybrid_detections(cv_res, yolo_res, pc_res)
    img = np.zeros((640, 640, 3), dtype=np.uint8)

    verdict_fail = engine.arbitrate_bare_pcb_hybrid(
        inspection_id="H-FAIL",
        timestamp="2026-12-15T15:00:00Z",
        correlated_defects=items,
        classical_result=cv_res,
        yolo_result=yolo_res,
        patchcore_result=pc_res,
        total_latency_ms=45.0,
        visualizations={"bbox_vis": img},
        execution_device="cpu",
    )
    assert verdict_fail.decision == "FAIL"
    assert verdict_fail.inspection_mode == "Hybrid"

    # Unaligned registration must force REVIEW even if YOLO/CV found 0 boxes
    bad_reg = BarePCBInspectionResult(
        inspection_id="H-REV",
        timestamp="2026-12-15T15:00:00Z",
        registration_info={"is_aligned": False, "inlier_ratio": 0.1, "error_px": 40.0, "message": "Poor"},
    )
    verdict_rev = engine.arbitrate_bare_pcb_hybrid(
        inspection_id="H-REV",
        timestamp="2026-12-15T15:00:00Z",
        correlated_defects=[],
        classical_result=bad_reg,
        yolo_result=None,
        patchcore_result=None,
        total_latency_ms=10.0,
        visualizations={"bbox_vis": img},
        execution_device="cpu",
    )
    assert verdict_rev.decision == "REVIEW"

    # Strong PatchCore anomaly with zero boxes must trigger REVIEW (not PASS!)
    verdict_pc_rev = engine.arbitrate_bare_pcb_hybrid(
        inspection_id="H-PCREV",
        timestamp="2026-12-15T15:00:00Z",
        correlated_defects=[],
        classical_result=None,
        yolo_result=None,
        patchcore_result=pc_res,
        total_latency_ms=25.0,
        visualizations={"bbox_vis": img},
        execution_device="cpu",
    )
    assert verdict_pc_rev.decision == "REVIEW"


def test_router_rejects_corrupted_or_blank_inputs(tmp_path):
    router = BarePCBRouter()
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="negligible contrast"):
        router.inspect(mode="Classical CV", test_bgr=blank, reference_bgr=blank)

    with pytest.raises(ValueError, match="Unsupported Bare PCB inspection mode"):
        noisy = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        router.inspect(mode="InvalidMode", test_bgr=noisy)


def test_ai_reporting_and_history_persistence(tmp_path):
    engine = UnifiedDecisionEngine()
    cv_res, yolo_res, pc_res = _make_sample_outputs()
    items = correlate_hybrid_detections(cv_res, yolo_res, pc_res)
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    verdict = engine.arbitrate_bare_pcb_hybrid(
        inspection_id="HYB-RPT-01",
        timestamp="2026-12-15T15:00:00Z",
        correlated_defects=items,
        classical_result=cv_res,
        yolo_result=yolo_res,
        patchcore_result=pc_res,
        total_latency_ms=42.5,
        visualizations={"bbox_vis": img},
        execution_device="cpu",
    )

    j_path = JSONReporter.save_report(verdict, tmp_path / "hyb.json")
    j_data = json.loads(j_path.read_text(encoding="utf-8"))
    assert j_data["inspection_mode"] == "Hybrid"
    assert j_data["anomaly_detection"]["score"] == pytest.approx(0.72, abs=1e-4)
    assert "source_models" in j_data["defects_catalog"][0]

    c_path = CSVReporter.export_defects_csv(verdict, tmp_path / "hyb.csv")
    assert "source_models" in c_path.read_text(encoding="utf-8")

    p_path = PDFReporter.generate_pdf_report(verdict, tmp_path / "hyb.pdf")
    assert p_path.read_bytes()[:4] == b"%PDF"

    hist = HistoryManager(tmp_path / "test_hist.db")
    hist.add_inspection(verdict)
    recs = hist.list_inspections(limit=5)
    assert len(recs) == 1
    assert recs[0]["inspection_mode"] == "Hybrid"
    assert recs[0]["execution_device"] == "cpu"
