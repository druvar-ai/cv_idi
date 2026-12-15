# Phase 2 System Architecture — Multi-Model Intelligent PCB Inspection

**Course:** ACSC502 — Computer Vision  
**Phase:** Phase 2 — Classical + Intelligent Computer Vision  

---

## 1. Architectural Principles

Phase 2 extends the Phase 1 Classical CV AOI system without deleting, replacing, or weakening any Phase 1 capability:

1. **Preserved Phase 1 Baselines:**
   - `BarePCBInspectionPipeline` (`app/inspection/bare_pcb/pipeline.py`): ORB-RANSAC registration, dual-polarity subtraction, connected-component extraction, and deterministic morphological rules.
   - `PCBAInspectionPipeline` (`app/inspection/assembled_pcb/pipeline.py`): Board homography, component ROI extraction, Normalized Cross-Correlation (NCC), and moment-based orientation checks.
   - `BarePCBEvaluator` and `PCBAEvaluator` remain untouched for backwards-compatible baseline benchmarking.
2. **Domain-Aware Routing (`app/inference/bare_pcb_router.py`):**
   - Bare PCB supports four selectable modes: **Classical CV**, **YOLO11**, **PatchCore**, and **Hybrid**.
   - PCBA retains **Classical CV** only, because dataset auditing (`docs/PHASE2_DATASET_AUDIT.md`) proved insufficient multi-board training data for PCBA PatchCore or Siamese models; untrained models are never exposed as active UI options.
3. **Zero Silent Double-Counting & Source Provenance:**
   - In **Hybrid** mode, Classical CV, YOLO11, and PatchCore each retain their own raw outputs and confidence/anomaly metrics. Overlapping Classical CV and YOLO11 detections are correlated via IoU / center-containment into a single physical defect item with explicit `source_models` provenance.

---

## 2. End-to-End Pipeline Diagram

```
                        [ Image Acquisition & ImageValidator ]
                        (Format, Bounds, Contrast Std Check)
                                          │
            ┌─────────────────────────────┴─────────────────────────────┐
            ▼                                                           ▼
  [ MODULE A: BARE PCB ROUTER ]                              [ MODULE B: PCBA ]
  Mode Selection:                                            Classical CV (Preserved)
  ├─ Classical CV ──► ORB/RANSAC + Dual Subtraction          ├─ Board Homography
  ├─ YOLO11       ──► Supervised 6-Class Detector            ├─ Component ROI Grid / XML
  ├─ PatchCore    ──► WideResNet-50-2 Coreset Anomaly Map    ├─ NCC + Moment Orientation
  └─ Hybrid       ──► Classical + YOLO11 + PatchCore         └─ Extension Interfaces (Deferred):
                      ├─ IoU + Containment Correlation          • BasePCBAAnomalyDetector
                      └─ Local Heatmap Evidence Extraction      • BaseComponentComparator
            │                                                           │
            └─────────────────────────────┬─────────────────────────────┘
                                          ▼
                      [ UnifiedDecisionEngine (PASS / FAIL / REVIEW) ]
                      • Validation-calibrated YOLO & PatchCore thresholds
                      • Registration quality guards (no silent PASS on bad inputs)
                                          │
            ┌─────────────────────────────┼─────────────────────────────┐
            ▼                             ▼                             ▼
   [ SQLite History ]         [ JSON / CSV / PDF Reports ]      [ 5-Page Streamlit UI ]
   (Mode, Device, Score)      (Source provenance & evidence)    (Cached models, offline-safe)
```

---

## 3. Model Components

### 3.1 YOLO11 Supervised Bare PCB Detector (`app/models/yolo_detector.py`)
- **Task:** Single-stage bounding-box detection and classification of 6 bare PCB defect classes:
  - `0: open`, `1: short`, `2: mouse_bite`, `3: spur`, `4: pin_hole`, `5: spurious_copper`.
- **Candidates Benchmarked:** `yolo11n` (2.59M params) vs `yolo11s` (9.42M params) at `640 x 640` input resolution.
- **Outputs:** Class ID, canonical label, bounding box `(x1, y1, x2, y2)`, calibrated confidence, per-class counts, and annotated BGR overlay.

### 3.2 PatchCore Normal-Only Anomaly Detector (`app/models/patchcore_detector.py`)
- **Task:** Unsupervised/normal-only detection of anomalous visual regions without requiring defect labels during training.
- **Backbone:** ImageNet-1K pretrained `wide_resnet50_2` (frozen feature extractor).
- **Spatial Feature Aggregation:** Intermediate feature maps from `["layer2", "layer1"]` at `320 x 320` input (`40 x 40 = 1,600` patches per board), locally aggregated via `AvgPool2d(3x3, stride=1, padding=1)`, concatenated (`512 + 256 = 768` channels), and L2-normalized.
- **Memory Bank & Coreset:** Fit exclusively on `773` SHA-256-unique defect-free `_temp.jpg` templates (`1,236,800` raw patches) via deterministic two-stage hierarchical greedy k-center coreset subsampling (`projection_dim=128`, `seed=42`, stored in `float16`).
- **Scoring & Heatmap:** Nearest-neighbor L2 distance with PatchCore `k=9` neighborhood reweighting for image-level score, plus Gaussian-smoothed (`sigma=4.0`) upsampled `640 x 640` anomaly heatmap (`COLORMAP_JET` overlay).

### 3.3 Hybrid Evidence Correlation & Decision Engine (`app/inspection/decision_engine.py`)
- **Correlation:** Matches YOLO11 boxes against Classical CV boxes when `IoU >= 0.25` (or center-contained with `IoU >= 0.05`) to prevent counting the same defect twice. Attaches local PatchCore anomaly ratio (`local_max / threshold`) inside each detected box without converting anomaly scores into YOLO class probabilities.
- **Arbitration (`PASS` / `FAIL` / `REVIEW`):**
  - Low contrast, corrupted input, failed registration, low inlier ratio (`< 0.40`), or high residual error (`> 25 px`) always force `REVIEW` (never `PASS`).
  - Corroborated detections, high-confidence YOLO11 detections (`>= 0.45`), or locally PatchCore-supported detections trigger `FAIL`.
  - Uncorroborated low-confidence detections or image-level PatchCore anomalies without discrete defect boxes trigger `REVIEW`.

---

## 4. Repository Module Layout

- `app/models/`: `metadata.py`, `yolo_detector.py`, `patchcore_detector.py`, `pcba_extensions.py`
- `app/training/`: `dataset_prep.py`, `yolo_trainer.py`, `patchcore_trainer.py`
- `app/inference/`: `bare_pcb_router.py`
- `app/inspection/`: `decision_engine.py` + preserved `bare_pcb/` and `assembled_pcb/`
- `app/evaluation/`: `phase2_evaluator.py` + preserved `evaluator_bare.py`, `evaluator_pcba.py`, `metrics.py`
- `configs/`: `yolo_bare_pcb.yaml`, `patchcore_bare_pcb.yaml`, `phase2_routing.yaml` + preserved Phase 1 configs
- `scripts/`: `download_deeppcb.py`, `prepare_deeppcb_yolo.py`, `train_yolo.py`, `train_patchcore.py`, `select_models.py`, `evaluate_phase2.py`, `verify_phase2.py`
