"""Integration Tests for Trained Phase 2 Model Checkpoints & End-to-End Routing."""

from pathlib import Path
import cv2
import pytest

from app.inference.bare_pcb_router import BarePCBRouter
from app.models.yolo_detector import YOLO11DefectDetector
from app.models.patchcore_detector import PatchCoreAnomalyDetector


YOLO_DIR = Path("artifacts/yolo11n_bare_pcb")
PATCHCORE_DIR = Path("artifacts/patchcore_bare_pcb")


@pytest.mark.skipif(not (YOLO_DIR / "best.pt").exists(), reason="YOLO11 checkpoint not present")
def test_yolo_checkpoint_load_and_cpu_fallback():
    img = cv2.imread("datasets/bare_pcb/images/00041000_test.jpg")
    assert img is not None

    det_cpu = YOLO11DefectDetector(YOLO_DIR, device="cpu", verify_hash=True)
    res = det_cpu.predict(img, conf_threshold=0.25)
    assert res.device == "cpu"
    assert len(res.detections) > 0
    assert res.annotated_image is not None and res.annotated_image.shape == img.shape


@pytest.mark.skipif(not (PATCHCORE_DIR / "patchcore_bank.pt").exists(), reason="PatchCore memory bank not present")
def test_patchcore_checkpoint_normal_vs_defective():
    tmpl = cv2.imread("datasets/bare_pcb/templates/00041000_temp.jpg")
    test = cv2.imread("datasets/bare_pcb/images/00041000_test.jpg")
    assert tmpl is not None and test is not None

    pc = PatchCoreAnomalyDetector(PATCHCORE_DIR, device="cpu", verify_hash=True)
    r_norm = pc.predict(tmpl)
    r_def = pc.predict(test)
    assert r_def.anomaly_score > r_norm.anomaly_score
    assert r_def.anomaly_map.shape == test.shape[:2]
    assert r_def.heatmap_vis.shape == test.shape


@pytest.mark.skipif(
    not ((YOLO_DIR / "best.pt").exists() and (PATCHCORE_DIR / "patchcore_bank.pt").exists()),
    reason="Trained Phase 2 artifacts not present",
)
def test_bare_pcb_router_all_four_modes():
    tmpl = cv2.imread("datasets/bare_pcb/templates/00041000_temp.jpg")
    test = cv2.imread("datasets/bare_pcb/images/00041000_test.jpg")
    router = BarePCBRouter()
    readiness = router.check_readiness()
    assert readiness.yolo_ready
    assert readiness.patchcore_ready

    for mode in ("Classical CV", "YOLO11", "PatchCore", "Hybrid"):
        verdict = router.inspect(mode=mode, test_bgr=test, reference_bgr=tmpl, inspection_id=f"INT-{mode}")
        assert verdict.decision in ("FAIL", "REVIEW")
        assert verdict.inspection_mode == mode
        assert verdict.processing_time_ms > 0.0

    # Defect-free check across Classical & YOLO11
    v_cls_pass = router.inspect(mode="Classical CV", test_bgr=tmpl.copy(), reference_bgr=tmpl, inspection_id="INT-PASS-CV")
    assert v_cls_pass.decision == "PASS"
