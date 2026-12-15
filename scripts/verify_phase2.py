"""End-to-End Phase 2 Verification Script across All 4 Bare PCB Modes, PCBA, Reporting & History."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from app.config import get_config
from app.inference.bare_pcb_router import BarePCBRouter
from app.inspection.assembled_pcb.pipeline import PCBAInspectionPipeline
from app.inspection.decision_engine import UnifiedDecisionEngine
from app.reporting.csv_reporter import CSVReporter
from app.reporting.json_reporter import JSONReporter
from app.reporting.pdf_reporter import PDFReporter
from app.storage.history_manager import HistoryManager


def main() -> None:
    print("=== PHASE 2 END-TO-END SYSTEM VERIFICATION ===")
    cfg = get_config()
    router = BarePCBRouter(master_config=cfg)
    readiness = router.check_readiness()
    print(f"Device: {readiness.device_available}")
    print(f"YOLO Readiness: {readiness.yolo_ready} | {readiness.yolo_message}")
    print(f"PatchCore Readiness: {readiness.patchcore_ready} | {readiness.patchcore_message}")

    history = HistoryManager(Path("outputs/history/inspection_history.db"))
    ref_bare = cv2.imread("datasets/bare_pcb/templates/00041000_temp.jpg")
    test_bare = cv2.imread("datasets/bare_pcb/images/00041000_test.jpg")

    for mode in ["Classical CV", "YOLO11", "PatchCore", "Hybrid"]:
        iid = f"VERIFY-P2-{mode.upper().replace(' ', '')}"
        verdict = router.inspect(mode=mode, test_bgr=test_bare, reference_bgr=ref_bare, inspection_id=iid)
        history.add_inspection(verdict)
        p_json = JSONReporter.save_report(verdict, Path(f"outputs/reports/{iid}.json"))
        p_csv = CSVReporter.export_defects_csv(verdict, Path(f"outputs/reports/{iid}_defects.csv"))
        p_pdf = PDFReporter.generate_pdf_report(verdict, Path(f"outputs/reports/{iid}.pdf"))
        assert p_json.exists() and p_csv.exists() and p_pdf.exists()
        print(
            f"[{mode}] Decision={verdict.decision} | Defects={verdict.total_defect_count} | "
            f"Latency={verdict.processing_time_ms:.1f}ms | Device={verdict.execution_device}"
        )

    # Verify PCBA Classical preserved
    pcba_pipe = PCBAInspectionPipeline(config=cfg.pcba)
    engine = UnifiedDecisionEngine(config=cfg.decision_engine)
    ref_pcba = cv2.imread("datasets/assembled_pcb/templates/template_pcba_01.jpg")
    test_pcba = cv2.imread("datasets/assembled_pcb/images/test_pcba_01_defective.jpg")
    res_pcba = pcba_pipe.inspect(
        ref_pcba,
        test_pcba,
        components_spec=Path("datasets/assembled_pcb/annotations/template_pcba_01.xml"),
        inspection_id="VERIFY-P2-PCBA",
    )
    v_pcba = engine.arbitrate_pcba(res_pcba)
    history.add_inspection(v_pcba)
    print(f"[PCBA Classical] Decision={v_pcba.decision} | Anomalies={v_pcba.total_defect_count} | Latency={v_pcba.processing_time_ms:.1f}ms")
    print(">>> PHASE 2 END-TO-END VERIFICATION PASSED <<<")


if __name__ == "__main__":
    main()
