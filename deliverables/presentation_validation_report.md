# ACSC502 Final Phase 2 Presentation — Validation & QA Report

**Deliverable:** `deliverables/final_phase2_presentation.pptx`  
**Generator Script:** `deliverables/presentation_source.py`  
**Generated Assets Directory:** `deliverables/assets/`  
**Repository & Branch:** `https://github.com/druvar-ai/cv_idi` (`phase2-multi-model`, base evaluation commit `bdcd97e`)  

---

## 1. Structural & Editability Verification

Programmatic inspection of `deliverables/final_phase2_presentation.pptx` after final build:

- **Slide Count:** 21 slides (16:9 widescreen, `13.333 in × 7.5 in`)
- **File Size:** `12.12 MB`
- **Native Editable Charts:** 6 (`python-pptx` clustered column charts on Slides 5, 11, 12, 13, 15, and 17)
- **Editable Tables:** 5 (Slides 11, 12, 14, 16, and 17)
- **Architecture Diagrams:** Editable PowerPoint shapes and arrows (Slides 6, 10, 14, 16, and 18)
- **Genuine Embedded Visuals:** 23 images across dataset samples, Phase 1 intermediate outputs (`docs/screenshots/`), YOLO11n training curves (`runs/yolo_bare_pcb/yolo11n_e50/results.png`), strict-test inference outputs (`deliverables/assets/`), and live Streamlit UI captures (`http://127.0.0.1:8502`)
- **Speaker Notes:** Populated across all 21 slides (`21 / 21`)
- **Slide Numbering & Chrome:** Consistent header bar, section badge, footer attribution, and slide counter (`Slide 1 / 21` through `Slide 21 / 21`)

---

## 2. Slide Inventory & Visual Asset Traceability

| Slide | Section / Topic | Key Assets / Native Elements |
|---:|---|---|
| 1 | Title Slide (Editable Student/USN Placeholders) | Metadata card + `test_yolo11_vis.png` + `pcba_bounding_boxes.png` |
| 2 | Problem Statement: Bare PCB vs. PCBA | Domain contrast cards + `deeppcb_test_gt_sample.png` + `pcba_test.png` |
| 3 | Objectives and Project Scope | 5-objective roadmap + Verified vs. Not-Claimed scope cards |
| 4 | Literature Survey & Existing Approaches | Verified repo citations (Bradski 2000, Tang et al. 2019, Roth et al. 2022, Pradhan, Mineo et al. 2023) |
| 5 | Dataset Description: DeepPCB | Dataset specs + Native class distribution chart (`n=332` strict test, `2,095` boxes) + `deeppcb_template_sample.png` & `deeppcb_test_gt_sample.png` |
| 6 | Phase 1: Classical CV Architecture | Editable shape flowchart for Image Loader -> Preprocessing -> Module A/B -> Decision Engine -> Reporting |
| 7 | Phase 1 Bare PCB Inspection (Module A) | Pipeline steps + `bare_pcb_reference.png`, `bare_pcb_aligned.png`, `bare_pcb_difference.png`, `bare_pcb_bounding_boxes.png` |
| 8 | Phase 1 Assembled PCBA Inspection (Module B) | NCC/Moments specs + `pcba_bounding_boxes.png` + `pcba_difference_heatmap.png` |
| 9 | Phase 1 Limitations & Motivation for Phase 2 | Empirical limitations on strict test vs. Phase 2 design drivers |
| 10 | Phase 2 Multi-Model Inspection Architecture | Editable architecture diagram separating Module A (4 modes) and Module B (Classical CV retained; DL/Siamese deferred) |
| 11 | Dataset Preparation & Leakage Prevention | Native split bar chart (`775 / 200 / 332 / 168 quarantined / 25 legacy`) + group allocation table + audit notes |
| 12 | YOLO11n Model Development & Selection | Training hyperparameters + `results.png` (40 epochs) + Native `YOLO11n` vs. `YOLO11s` validation chart + resource table |
| 13 | YOLO11n Strict Test Results (`n = 332`) | 6 KPI cards + Native per-class `Class-Aware F1` & `AP@0.5` chart + `test_yolo11_vis.png` |
| 14 | PatchCore Anomaly Detection Pipeline | Editable pipeline boxes + Memory bank spec table + No-semantic-classification clarifier |
| 15 | PatchCore Evaluation & Limitations | 6 KPI cards + Native `Val` vs. `Strict Test` chart + `test_patchcore_heatmap.png` + mask limitation note |
| 16 | Hybrid Inspection Engine (Experimental) | Editable correlation pipeline + Strict test table + `test_hybrid_vis.png` + latency trade-off verdict |
| 17 | Phase 1 vs. Phase 2 Comparison (`n = 332`) | Native `Localization F1` & `Class-Aware F1` chart + Separate PatchCore AUROC card + `test_classical_vis.png` vs. `test_yolo11_vis.png` + Legacy isolation warning |
| 18 | Application Demonstration (Live Streamlit) | Workflow ribbon + 5 live browser captures (`ui_page1_dashboard.png` .. `ui_page5_system_info.png`) |
| 19 | Current Limitations and Future Scope | Two balanced columns distinguishing implemented boundaries from future work |
| 20 | Conclusion and Verified References | Key project conclusions + 6 verified bibliography entries |
| 21 | Technical Viva & Questions (`Q&A`) | Closing card + 4 quick-reference metric summary cards |

---

## 3. Metric Cross-Verification Against Repository Artifacts

All numerical values in the presentation were verified against `artifacts/manifests/phase2_evaluation_results.json`, `artifacts/manifests/deeppcb_split_manifest.json`, `artifacts/selected_models.json`, `configs/phase2_routing.yaml`, and `runs/yolo_bare_pcb/yolo11n_e50/args.yaml`:

- **Dataset Splits (`split_hash=2e020191...`):** Train `775` pairs (`773` unique templates, `5,508` boxes), Val `200` pairs (`1,185` boxes), Strict Test `332` pairs (`2,095` boxes), Quarantined overlaps `168` pairs (`1,045` boxes), Legacy Curated Holdout `25` pairs (`180` boxes).
- **YOLO11 Model Selection (`val`, `n=200`):** `yolo11n` (`mAP@0.5=0.9116`, `Class F1=0.8638`, `5.25 MB`, `55.8 MB VRAM`, `8.83 ms`) selected over `yolo11s` (`mAP@0.5=0.9202`, `Class F1=0.8453`, `18.29 MB`, `110.6 MB VRAM`, `8.06 ms`).
- **Strict Test (`n=332`, `IoU >= 0.33`):**
  - Classical CV: `Loc F1 = 0.6791`, `Class F1 = 0.3676`, `Mean IoU = 0.6759`, `Median Latency = 362.68 ms` (`2.8 FPS`).
  - YOLO11n (`conf=0.45`): `mAP@0.5 = 0.9674`, `mAP@0.5:0.95 = 0.7572`, `Loc F1 = 0.9417`, `Class F1 = 0.9324` (`P=0.9048`, `R=0.9618`), `Mean IoU = 0.8680`, `Median Latency = 9.18 ms` (`108.9 FPS`).
  - PatchCore (`thr=0.397429`, `332` normal + `332` defective): `Image AUROC = 0.7848`, `Sensitivity = 0.6355`, `Specificity = 0.7681`, `FPR = 0.2319`, `Precision = 0.7326`, `F1 = 0.6806`, `Median Latency = 21.41 ms` (`46.7 FPS`), `18.12 MB`.
  - Hybrid (Experimental): `Loc F1 = 0.9451`, `Class F1 = 0.9358` (`P=0.9121`, `R=0.9609`), `Mean IoU = 0.8682`, `Median Latency = 421.47 ms` (`2.2 FPS`); Defective decisions `285 FAIL / 47 REVIEW / 0 PASS`; Normal (`n=50`) `50 PASS / 0 FAIL / 0 REVIEW`.
- **Legacy Phase 1 Evaluators (Isolated):** Curated 25-pair Bare PCB Localization F1 = `0.8241` (`60.2 ms`, Windows OpenCV `5.0.0.93`); PCBA 60-part benchmark F1 = `0.6429`.
- **Technical Accuracy Guardrails Verified:**
  - PCBA deep learning and Siamese learning are explicitly stated as deferred / not implemented.
  - No live factory hardware / camera / PLC / conveyor claims appear.
  - PatchCore is never mislabeled as a 6-class classifier and its AUROC is kept separate from detection F1.
  - YOLO11n (not Hybrid) is presented as the practical deployment default.
  - Quarantined overlapping test pairs (`168`) and contaminated `500`-pair results are not presented as final generalization metrics.

---

## 4. Visual Rendering & Layout QA

All 21 slides of `deliverables/final_phase2_presentation.pptx` were exported to `1600×900` PNG images via Microsoft PowerPoint COM automation (`Office16`) and visually inspected slide-by-slide:

1. **Initial Export Review (Slides 1–21):**
   - Identified automatic black chart titles rendered over dark cards on single-series charts (Slides 5 and 11).
   - Observed close horizontal label spacing between grouped bar labels on Slides 12 and 15.
   - Identified extra empty vertical space inside cards on Slides 19 and 20 and refined citation formatting (`[3]`, `[6]`) to remove unverified author phrasing.
2. **Post-Fix Regeneration & Re-Inspection:**
   - Disabled automatic native chart titles (`chart.has_title = False`) where card titles were already rendered above charts (Slides 5 and 11).
   - Adjusted chart `gap_width = 130` and `overlap = -18` so paired data labels stay distinct on Slides 12 and 15.
   - Increased body text readability on Slides 19 (`11 pt`) and 20 (`11 pt` / `10.5 pt`) and verified strict citation accuracy.
   - Re-generated `.pptx`, re-exported all 21 slides via PowerPoint COM, and visually confirmed zero text overflow, zero clipped labels, high dark-mode contrast, and clean alignment across affected slides.

**QA Status:** PASS — ready for final review, commit, and push on `phase2-multi-model`.
