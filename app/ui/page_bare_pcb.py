"""Page 2: Interactive Bare PCB Fabrication Inspection (Phase 1 Classical + Phase 2 AI/Hybrid)."""

import glob
from pathlib import Path
import cv2
import pandas as pd
import streamlit as st

from app.acquisition.loader import ImageLoader
from app.config import get_config
from app.inference.bare_pcb_router import BarePCBRouter
from app.reporting.json_reporter import JSONReporter
from app.reporting.csv_reporter import CSVReporter
from app.reporting.pdf_reporter import PDFReporter
from app.storage.history_manager import HistoryManager
from app.ui.components import get_status_badge_html


@st.cache_resource
def get_cached_bare_pcb_router() -> BarePCBRouter:
    """Cache BarePCBRouter across Streamlit reruns to avoid reloading model checkpoints."""
    return BarePCBRouter(master_config=get_config())


def render_bare_pcb_page(history: HistoryManager) -> None:
    """Render interactive bare PCB defect detection across Classical CV, YOLO11, PatchCore, and Hybrid modes."""
    st.markdown('<div class="main-header">Bare PCB Fabrication Inspection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Module A: Classical CV, YOLO11 Supervised Detection, PatchCore Normal-Only Anomaly Detection &amp; Hybrid Arbitration</div>',
        unsafe_allow_html=True,
    )

    router = get_cached_bare_pcb_router()
    readiness = router.check_readiness()

    # Model Readiness & Execution Device Banner
    all_ai_ready = readiness.yolo_ready and readiness.patchcore_ready
    with st.expander("Model Readiness & Compute Telemetry", expanded=not all_ai_ready):
        r1, r2, r3 = st.columns(3)
        with r1:
            if readiness.yolo_ready:
                st.success(f"**YOLO11:** {readiness.yolo_message}")
            else:
                st.warning(f"**YOLO11:** {readiness.yolo_message}")
        with r2:
            if readiness.patchcore_ready:
                st.success(f"**PatchCore:** {readiness.patchcore_message}")
            else:
                st.warning(f"**PatchCore:** {readiness.patchcore_message}")
        with r3:
            st.info(f"**Compute Device:** {readiness.device_available}")
        if not all_ai_ready:
            st.info(
                "Missing Phase 2 weights? Run `python scripts/setup_artifacts.py --verify` or "
                "`python scripts/setup_artifacts.py --rebuild-all` (see `docs/PHASE2_DEPLOYMENT_GUIDE.md`)."
            )

    # Mode Selection & Threshold Controls
    available_modes = ["Classical CV"]
    if readiness.yolo_ready:
        available_modes.append("YOLO11")
    if readiness.patchcore_ready:
        available_modes.append("PatchCore")
    if readiness.yolo_ready and readiness.patchcore_ready:
        available_modes.append("Hybrid")

    m_col1, m_col2, m_col3 = st.columns([2, 1, 1])
    with m_col1:
        mode_labels = {
            "Classical CV": "Classical CV",
            "YOLO11": "YOLO11 (Recommended)",
            "PatchCore": "PatchCore (Anomaly)",
            "Hybrid": "Hybrid (Experimental)",
        }
        default_idx = available_modes.index("YOLO11") if "YOLO11" in available_modes else 0
        selected_mode = st.radio(
            "Inspection Mode:",
            available_modes,
            index=default_idx,
            format_func=lambda m: mode_labels.get(m, m),
            horizontal=True,
        )
    with m_col2:
        yolo_conf = st.slider(
            "YOLO11 Conf Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            disabled=(selected_mode not in ("YOLO11", "Hybrid")),
        )
    with m_col3:
        pc_thresh_default = 0.50
        if readiness.patchcore_ready:
            try:
                pc_thresh_default = float(router.get_patchcore().threshold)
            except Exception:
                pc_thresh_default = 0.50
        pc_thresh = st.number_input(
            "PatchCore Threshold",
            min_value=0.05,
            max_value=5.00,
            value=round(pc_thresh_default, 4),
            step=0.02,
            format="%.4f",
            disabled=(selected_mode not in ("PatchCore", "Hybrid")),
        )

    # Input Mode Selection
    source_mode = st.radio(
        "Select Image Acquisition Source:",
        ["Curated DeepPCB Benchmark Samples", "Upload Custom Image Pair"],
        horizontal=True,
    )

    ref_bgr = None
    test_bgr = None
    sample_id = "custom"

    if source_mode == "Curated DeepPCB Benchmark Samples":
        sample_dir = Path("datasets/bare_pcb")
        img_files = sorted(glob.glob(str(sample_dir / "images" / "*_test.jpg")))
        if not img_files:
            st.error("No curated bare PCB samples found in datasets/bare_pcb/images.")
            return

        sample_names = [Path(p).stem.replace("_test", "") for p in img_files]
        col_sel, col_mode = st.columns([2, 1])
        with col_sel:
            selected_sample = st.selectbox("Select Test Board:", sample_names, index=0)
        with col_mode:
            test_type = st.radio(
                "Test Target:",
                ["Defective Board", "Defect-Free Reference (Pass Test)"],
                horizontal=True,
            )

        sample_id = selected_sample
        ref_path = sample_dir / "templates" / f"{selected_sample}_temp.jpg"
        test_path = (
            sample_dir / "images" / f"{selected_sample}_test.jpg"
            if test_type == "Defective Board"
            else ref_path
        )

        ref_img_obj, _ = ImageLoader.load_from_path(ref_path)
        test_img_obj, _ = ImageLoader.load_from_path(test_path)

        if ref_img_obj and test_img_obj:
            ref_bgr = ref_img_obj.image_bgr
            test_bgr = test_img_obj.image_bgr
    else:
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            ref_label = (
                "Upload Golden Reference (Template) PCB"
                if selected_mode in ("Classical CV", "Hybrid")
                else "Optional: Upload Golden Reference PCB"
            )
            u_ref = st.file_uploader(ref_label, type=["jpg", "jpeg", "png", "bmp"])
        with u_col2:
            u_test = st.file_uploader("Upload Test PCB Board", type=["jpg", "jpeg", "png", "bmp"])

        if u_test:
            test_img_obj, val_test = ImageLoader.load_from_bytes(u_test.read(), source_name=u_test.name)
            if not val_test.is_valid:
                st.error(f"Test Image Error: {val_test.message}")
            else:
                test_bgr = test_img_obj.image_bgr
                sample_id = Path(u_test.name).stem
        if u_ref:
            ref_img_obj, val_ref = ImageLoader.load_from_bytes(u_ref.read(), source_name=u_ref.name)
            if not val_ref.is_valid:
                st.error(f"Reference Image Error: {val_ref.message}")
            else:
                ref_bgr = ref_img_obj.image_bgr

    ready_to_run = test_bgr is not None and (
        ref_bgr is not None or selected_mode in ("YOLO11", "PatchCore")
    )

    if ready_to_run:
        ref_info = f"Reference ({ref_bgr.shape[1]}x{ref_bgr.shape[0]}), " if ref_bgr is not None else "No reference (AI-only), "
        st.success(f"Inputs Validated: {ref_info}Test ({test_bgr.shape[1]}x{test_bgr.shape[0]}) | Mode: {selected_mode}")

        if st.button(f"Start {selected_mode} AOI Inspection", type="primary", use_container_width=True):
            try:
                with st.spinner(f"Executing {selected_mode} Bare PCB Inspection..."):
                    verdict = router.inspect(
                        mode=selected_mode,
                        test_bgr=test_bgr,
                        reference_bgr=ref_bgr,
                        inspection_id=f"INSP-BARE-{selected_mode.upper().replace(' ', '')}-{sample_id}",
                        yolo_conf_threshold=yolo_conf,
                        patchcore_threshold=pc_thresh,
                    )
                    history.add_inspection(verdict)
            except Exception as exc:
                st.error(f"Inspection failed: {exc}")
                return

            # Display Verdict Summary Banner
            st.markdown("---")
            v_col1, v_col2, v_col3, v_col4, v_col5 = st.columns([1.3, 2.5, 1.0, 1.1, 1.2])
            with v_col1:
                st.markdown(f"### Verdict: {get_status_badge_html(verdict.decision)}", unsafe_allow_html=True)
            with v_col2:
                st.markdown(f"**Decision Reason:** {verdict.decision_reason}")
            with v_col3:
                st.metric("Defects", verdict.total_defect_count)
            with v_col4:
                st.metric("Latency", f"{verdict.processing_time_ms:.1f} ms")
            with v_col5:
                if verdict.anomaly_score is not None:
                    st.metric("PatchCore Score", f"{verdict.anomaly_score:.3f}", f"Thr: {verdict.anomaly_threshold:.3f}")
                else:
                    st.metric("Device", verdict.execution_device.split(":")[0])

            # Mode-Aware Multi-Tab Visualizations
            vis = verdict.visualizations
            if selected_mode == "Classical CV":
                tabs = st.tabs([
                    "1. Detected Bounding Boxes",
                    "2. Dual-Polarity Difference Map",
                    "3. Contours & Defect Mask",
                    "4. Alignment & Registration",
                    "5. Side-by-Side Original Inputs",
                ])
                with tabs[0]:
                    st.image(cv2.cvtColor(vis["bbox_vis"], cv2.COLOR_BGR2RGB), caption="Classical CV Defect Bounding Boxes", use_container_width=True)
                with tabs[1]:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(cv2.cvtColor(vis["difference_image"], cv2.COLOR_BGR2RGB), caption="Dual-Polarity Map (Blue=Deficit, Red=Excess)", use_container_width=True)
                    with c2:
                        st.image(vis["binary_mask"], caption="Cleaned Binary Defect Mask", use_container_width=True)
                with tabs[2]:
                    st.image(cv2.cvtColor(vis["contour_vis"], cv2.COLOR_BGR2RGB), caption="Defect Contours", use_container_width=True)
                with tabs[3]:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB), caption="Reference", use_container_width=True)
                    with c2:
                        st.image(cv2.cvtColor(vis["aligned_test"], cv2.COLOR_BGR2RGB), caption=f"Aligned Test (Error: {verdict.quality_metrics.get('alignment_error_px', 0):.2f}px)", use_container_width=True)
                with tabs[4]:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB), caption="Original Template", use_container_width=True)
                    with c2:
                        st.image(cv2.cvtColor(test_bgr, cv2.COLOR_BGR2RGB), caption="Original Test", use_container_width=True)

            elif selected_mode == "YOLO11":
                tabs = st.tabs(["1. YOLO11 Detections", "2. Original Test Input"])
                with tabs[0]:
                    st.image(cv2.cvtColor(vis["bbox_vis"], cv2.COLOR_BGR2RGB), caption=f"YOLO11 Supervised Detections ({verdict.execution_device})", use_container_width=True)
                with tabs[1]:
                    st.image(cv2.cvtColor(test_bgr, cv2.COLOR_BGR2RGB), caption="Original Test Board", use_container_width=True)

            elif selected_mode == "PatchCore":
                tabs = st.tabs(["1. PatchCore Anomaly Heatmap", "2. Original Test Input"])
                with tabs[0]:
                    st.image(
                        cv2.cvtColor(vis["patchcore_heatmap"], cv2.COLOR_BGR2RGB),
                        caption=f"PatchCore Anomaly Heatmap (Score={verdict.anomaly_score:.4f}, Thr={verdict.anomaly_threshold:.4f})",
                        use_container_width=True,
                    )
                with tabs[1]:
                    st.image(cv2.cvtColor(test_bgr, cv2.COLOR_BGR2RGB), caption="Original Test Board", use_container_width=True)

            else:  # Hybrid
                tabs = st.tabs([
                    "1. Hybrid Correlated Detections",
                    "2. YOLO11 vs PatchCore Heatmap",
                    "3. Classical Difference & Alignment",
                    "4. Original Inputs",
                ])
                with tabs[0]:
                    st.image(
                        cv2.cvtColor(vis["bbox_vis"], cv2.COLOR_BGR2RGB),
                        caption="Hybrid Evidence Overlay (Red = Multi-Model Corroborated, Orange = Single-Source)",
                        use_container_width=True,
                    )
                with tabs[1]:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(cv2.cvtColor(vis["yolo_vis"], cv2.COLOR_BGR2RGB), caption="YOLO11 Detections", use_container_width=True)
                    with c2:
                        st.image(
                            cv2.cvtColor(vis["patchcore_heatmap"], cv2.COLOR_BGR2RGB),
                            caption=f"PatchCore Anomaly Map (Score={verdict.anomaly_score:.4f} / Thr={verdict.anomaly_threshold:.4f})",
                            use_container_width=True,
                        )
                with tabs[2]:
                    if "difference_image" in vis and vis["difference_image"] is not None:
                        c1, c2 = st.columns(2)
                        with c1:
                            st.image(cv2.cvtColor(vis["difference_image"], cv2.COLOR_BGR2RGB), caption="Classical Dual-Polarity Difference", use_container_width=True)
                        with c2:
                            st.image(cv2.cvtColor(vis["classical_bbox_vis"], cv2.COLOR_BGR2RGB), caption="Classical CV Detections", use_container_width=True)
                    else:
                        st.info("No reference template supplied; Classical CV registration/subtraction skipped in Hybrid run.")
                with tabs[3]:
                    c1, c2 = st.columns(2)
                    with c1:
                        if ref_bgr is not None:
                            st.image(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB), caption="Original Template", use_container_width=True)
                    with c2:
                        st.image(cv2.cvtColor(test_bgr, cv2.COLOR_BGR2RGB), caption="Original Test", use_container_width=True)

            # Granular Defect Items Table
            if verdict.defects:
                st.subheader("Itemized Evidence & Defect Register")
                d_rows = []
                for d in verdict.defects:
                    d_rows.append({
                        "ID": d.id,
                        "Category": d.category.upper(),
                        "Severity": d.severity,
                        "Source Model(s)": " + ".join(d.source_models),
                        "Bounding Box [x1, y1, x2, y2]": str(list(d.bounding_box)),
                        "Confidence": f"{d.confidence:.2f}",
                        "PatchCore Local Ratio": (
                            f"{d.evidence['patchcore_local_ratio']:.2f}x"
                            if "patchcore_local_ratio" in d.evidence
                            else "N/A"
                        ),
                        "Evidence Details": d.details,
                    })
                st.dataframe(pd.DataFrame(d_rows), use_container_width=True, hide_index=True)

            # Export Buttons
            st.markdown("---")
            st.subheader("Export Inspection Audit Reports")
            e1, e2, e3 = st.columns(3)
            with e1:
                json_path = Path("outputs/reports") / f"{verdict.inspection_id}.json"
                JSONReporter.save_report(verdict, json_path)
                with open(json_path, "r", encoding="utf-8") as f:
                    st.download_button("Download JSON Report", f.read(), file_name=f"{verdict.inspection_id}.json", mime="application/json")
            with e2:
                csv_path = Path("outputs/reports") / f"{verdict.inspection_id}_defects.csv"
                CSVReporter.export_defects_csv(verdict, csv_path)
                with open(csv_path, "r", encoding="utf-8") as f:
                    st.download_button("Download CSV Defects", f.read(), file_name=f"{verdict.inspection_id}.csv", mime="text/csv")
            with e3:
                pdf_path = Path("outputs/reports") / f"{verdict.inspection_id}.pdf"
                PDFReporter.generate_pdf_report(verdict, pdf_path)
                with open(pdf_path, "rb") as f:
                    st.download_button("Download PDF Audit Report", f.read(), file_name=f"{verdict.inspection_id}.pdf", mime="application/pdf")
    elif selected_mode in ("Classical CV", "Hybrid") and test_bgr is not None and ref_bgr is None:
        st.info(f"Upload a Golden Reference template image for {selected_mode} registration, or switch to YOLO11 / PatchCore for reference-free inspection.")
