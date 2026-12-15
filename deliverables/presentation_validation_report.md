# ACSC502 Final Phase 2 Presentation — Validation & QA Report (10-Slide Edition)

**Deliverable:** `deliverables/final_phase2_presentation.pptx`  
**Generator Script:** `deliverables/presentation_source.py`  
**Assets Directory:** `deliverables/assets/`  
**Repository & Branch:** `https://github.com/druvar-ai/cv_idi` (`phase2-multi-model`)  

---

## 1. Structural & Editability Verification

Programmatic audit of the regenerated `deliverables/final_phase2_presentation.pptx`:

- **Slide Count:** **10 slides** (exact requirement met; `16:9` widescreen `13.333 in × 7.5 in`)
- **File Size:** `4.03 MB`
- **Native Editable Charts:** `2` (`python-pptx` clustered column charts on Slides 7 and 8)
- **Editable Tables:** `2` (DeepPCB strict group-disjoint split table on Slide 3; Phase 1 vs. Phase 2 benchmark table on Slide 8)
- **Architecture Diagrams:** Editable PowerPoint shapes and arrows (Slide 3 multi-model architecture and Slide 9 workflow bar)
- **Genuine Embedded Visuals:** `19` verified images across dataset samples, Phase 1 intermediate CV outputs (`docs/screenshots/`), YOLO11n training curves (`runs/yolo_bare_pcb/yolo11n_e50/results.png`), strict-test visualizations (`deliverables/assets/`), and live Streamlit UI captures (`ui_page1_dashboard.png`–`ui_page5_system_info.png`)
- **Speaker Notes:** Populated across all 10 slides (`10 / 10`) for technical explanation and viva defense
- **Slide Numbering & Chrome:** Consistent headers, section tags, footers, and slide counters (`Slide 1 / 10` through `Slide 10 / 10`)

---

## 2. Exact 10-Slide Structure & Rubric Coverage

| Slide | Title | ACSC502 Coverage & Visual Assets |
|---:|---|---|
| 1 | Title and Project Overview | Title, 1-sentence objective, editable student/USN placeholders, EWIT / AI&ML / ACSC502 metadata, `test_yolo11_vis.png`, `pcba_bounding_boxes.png` |
| 2 | Problem Statement, Objectives and Literature | Bare PCB vs. PCBA problem, manual inspection limits, 5 objectives, verified citations (Bradski 2000, Tang et al. 2019, Roth et al. 2022, Ultralytics YOLO11, Pradhan, Mineo et al. 2023) |
| 3 | Dataset and System Architecture | DeepPCB (`1,500` pairs, `640×640`, 6 classes, MIT), group-disjoint split (`775 / 200 / 332`, `168` quarantined, `25` legacy isolated), editable Phase 1+2 architecture diagram, `deeppcb_template_sample.png`, `deeppcb_test_gt_sample.png` |
| 4 | Phase 1: Classical Computer Vision | Preprocessing, ORB-RANSAC, dual subtraction, CCA, PCBA homography + NCC + moments; genuine `bare_pcb_aligned.png`, `bare_pcb_difference.png`, `bare_pcb_bounding_boxes.png`, `pcba_bounding_boxes.png` |
| 5 | Phase 1 Results and Limitations | Strict test KPIs (`Loc F1=0.6791`, `Class F1=0.3676`, `362.68 ms`), isolated legacy note (`F1=0.8241`), genuine `test_classical_vis.png` + `ui_page3_pcba.png`, 4 Phase 2 motivation drivers |
| 6 | Phase 2: Intelligent Models | YOLO11n training/selection vs. YOLO11s, normal-only PatchCore (`WideResNet-50-2`, `1%` coreset = `18.12 MB`), experimental Hybrid correlation, `results.png`, explicit PCBA DL & Siamese deferral notice |
| 7 | Phase 2 Results | Strict `332`-pair KPIs (YOLO11n `mAP@0.5=0.9674`, `mAP@0.5:0.95=0.7572`, `Class F1=0.9324`, `P=0.9048`, `R=0.9618`, `9.18 ms`; PatchCore `AUROC=0.7848`, `F1=0.6806`, `FPR=0.2319`; Hybrid `Class F1=0.9358`, `421.47 ms`), native per-class chart, `test_yolo11_vis.png`, `test_patchcore_heatmap.png`, `test_hybrid_vis.png` |
| 8 | Phase 1 vs Phase 2 Comparison | Native grouped F1 chart + strict benchmark table (`Classical CV`, `YOLO11n`, `Hybrid`), YOLO11n practical default conclusion, PatchCore role clarification, protocol & legacy isolation rules |
| 9 | Application Demonstration | End-to-end workflow ribbon, explicit uploaded-image scope note (no live camera), all 5 live Streamlit UI screenshots (`ui_page1_dashboard.png`–`ui_page5_system_info.png`) |
| 10 | Conclusion, Limitations and Future Scope | Completed roles (`YOLO11n` default), verified limitations (PCBA DL deferred, PatchCore FPR/no masks, Hybrid cost, no live factory hardware), future roadmap, brief verified references & Q&A |

---

## 3. Metric Cross-Verification Against Repository Manifests

All quantitative claims were verified directly against `artifacts/manifests/phase2_evaluation_results.json`, `artifacts/manifests/deeppcb_split_manifest.json`, `artifacts/selected_models.json`, `configs/phase2_routing.yaml`, and `runs/yolo_bare_pcb/yolo11n_e50/args.yaml`:

- **Splits:** Train `775` pairs (`773` unique templates, `5,508` boxes), Validation `200` (`1,185` boxes), Strict Test `332` (`2,095` boxes), Quarantined `168` (`1,045` boxes), Legacy Curated Holdout `25` (`180` boxes).
- **Classical CV (Strict 332 Test):** `Loc F1=0.6791`, `Class F1=0.3676`, `Mean IoU=0.6759`, `Median Latency=362.68 ms` (`2.8 FPS`).
- **YOLO11n (Strict 332 Test, `conf=0.45`):** `mAP@0.5=0.9674`, `mAP@0.5:0.95=0.7572`, `Loc F1=0.9417`, `Class F1=0.9324`, `P=0.9048`, `R=0.9618`, `Mean IoU=0.8680`, `Median Latency=9.18 ms` (`108.9 FPS`).
- **PatchCore (Strict 332 Normal vs. 332 Defective, `thr=0.397429`):** `Image AUROC=0.7848`, `F1=0.6806`, `FPR=0.2319`, `Sens=0.6355`, `Spec=0.7681`, `P=0.7326`, `Median Latency=21.41 ms` (`46.7 FPS`). Pixel AUROC/AUPRO omitted (no pixel masks in DeepPCB).
- **Hybrid Experimental (Strict 332 Test):** `Loc F1=0.9451`, `Class F1=0.9358`, `P=0.9121`, `R=0.9609`, `Median Latency=421.47 ms` (`2.2 FPS`). Decisions: Defective `285 FAIL / 47 REVIEW / 0 PASS`; Normal (`n=50`) `50 PASS`.

---

## 4. Visual Rendering & Layout QA

All 10 slides of `deliverables/final_phase2_presentation.pptx` were exported to `1600×900` PNGs via Microsoft PowerPoint COM (`Office16`) and inspected visually slide-by-slide:

1. **First Pass (Slides 1–10):** Verified readability, strict slide ordering, zero cropped text, clean native charts (`chart.has_title = False`, `gap_width = 130`, `overlap = -18`), and accurate UI/test visuals. Refined Slide 5 screenshot framing (`ui_page3_pcba.png` width/height aspect fit) and Slide 10 typography (`10 pt` cards, `9.5 pt` references) to improve balance.
2. **Second Pass (`slide_05.png`, `slide_10.png`):** Re-generated PPTX, re-exported all 10 PNGs via PowerPoint COM, and confirmed balanced spacing and zero overlaps.

**QA Status:** **PASS** — condensed 10-slide presentation ready for final commit, push, and faculty evaluation.
