# Intelligent PCB Defect Inspection System Using Classical and Intelligent Computer Vision

[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0%20%7C%205.1-green.svg)](https://opencv.org/)
[![PyTorch + YOLO11](https://img.shields.io/badge/Phase%202-YOLO11n%20%2B%20PatchCore-cyan.svg)](https://docs.ultralytics.com/models/yolo11/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56%2B-red.svg)](https://streamlit.io/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-orange.svg)](LICENSE)

> **Course:** Computer Vision — ACSC502 (5th Semester, AI & ML)  
> **Institution:** East West Institute of Technology (EWIT), Bengaluru  
> **Academic Year:** 2026–2027  
> **Repository:** [`https://github.com/druvar-ai/cv_idi`](https://github.com/druvar-ai/cv_idi)

---

## 1. Project Overview & Objectives

This repository contains the consolidated **Phase 1 (Classical Computer Vision)** and **Phase 2 (Intelligent Multi-Model Computer Vision)** Automated Optical Inspection (AOI) platform for Printed Circuit Boards (PCBs).

### Engineering Objectives
1. **Preserve Deterministic Classical CV (Phase 1):** Maintain verifiable OpenCV pipelines for Bare PCB (Module A) and Assembled PCBA (Module B), including `PASS / FAIL / REVIEW` arbitration, SQLite history logging, and JSON/CSV/PDF report exports.
2. **Supervised Bare PCB Classification (Phase 2 — YOLO11n):** Train and benchmark YOLO11 models on a leakage-free DeepPCB split across all six bare PCB defect classes, improving class-aware F1 from `0.3676` to `0.9324` while reducing median latency to `9.18 ms`.
3. **Normal-Only Anomaly Screening (Phase 2 — PatchCore):** Build a nominal feature memory bank (`WideResNet-50-2`) from defect-free templates to compute image-level anomaly scores and spatial heatmaps without requiring labeled defect examples.
4. **Evidence-Calibrated Hybrid Inspection:** Correlate Classical CV, YOLO11n, and PatchCore detections using validation-calibrated spatial matching (`IoU >= 0.25`) without double-counting physical defects or conflating anomaly scores with class confidence.
5. **Reproducible Local Deployment:** Deliver an offline-capable 5-page Streamlit application supporting GPU acceleration, CPU fallback, SHA-256 artifact checks, and full unit/integration test coverage.

---

## 2. System Architecture & Processing Pipeline

The system enforces strict domain separation between unpopulated copper pattern inspection (**Module A: Bare PCB**) and populated surface-mount assembly inspection (**Module B: PCBA**):

```
[ Uploaded / Benchmark Reference + Test Images ]
                       │
                       ▼
      [ Image Acquisition & Pre-Flight Validator ]
       (32–8192 px, format sanity, contrast >= 8.0)
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
[ MODULE A: BARE PCB ]      [ MODULE B: ASSEMBLED PCBA ]
 4 Selectable Engines:       Classical SMT CV Retained:
 1. YOLO11n (Default)        • Global Homography Alignment
 2. PatchCore (Anomaly)      • 60 XML Component ROIs
 3. Classical CV (Phase 1)   • Normalized Cross-Correlation (±24 px)
 4. Hybrid (Experimental)    • Central Moments Orientation (Δθ)
         │                    (PCBA DL & Siamese deferred — data limit)
         └─────────────┬─────────────┘
                       ▼
       [ Unified Decision Engine (PASS / FAIL / REVIEW) ]
                       │
                       ▼
   [ Overlays • SQLite History • JSON / CSV / PDF Reports ]
```

### 2.1 Phase 1: Classical Computer Vision (Preserved Baseline)
- **Shared Preprocessing:** Gaussian smoothing (`5×5`, `σ=1.0`), median filtering (`3×3`), CLAHE contrast normalization, Otsu binarization, and morphological opening/closing.
- **Module A — Bare PCB (`app/inspection/bare_pcb/`):**
  - **Registration:** `1,500` ORB keypoints + Lowe ratio test (`0.75`) + RANSAC homography (`inlier_ratio >= 0.40`, alignment error `<= 25.0 px`; degraded warps route to `REVIEW`).
  - **Dual-Polarity Subtraction:** Separately isolates copper deficit (`Ref − Test`: `open`, `mouse_bite`, `pin_hole`) and copper excess (`Test − Ref`: `short`, `spur`, `spurious_copper`), extracted via 8-connectivity connected-component analysis (`area >= 12 px`) and topological rules.
- **Module B — Assembled PCBA (`app/inspection/assembled_pcb/`):**
  - Global board homography registration + XML nominal ROI extraction (`60` SMD components).
  - Normalized Cross-Correlation (`TM_CCOEFF_NORMED`, `±24 px` search window) and central-moment orientation (`μ₂₀, μ₀₂, μ₁₁`) detecting **Missing**, **Shifted**, and **Rotated** components.

### 2.2 Phase 2: YOLO11n Supervised Object Detection
- **Candidates Benchmarked on Strict Validation (`n = 200`):** `yolo11n` vs. `yolo11s` (`imgsz=640`, `batch=16`, `AdamW`, cosine LR, `patience=12`, early-stopped at Epoch 40 on RTX 4060 Laptop GPU, `seed=42`, calibrated threshold `conf=0.45`).
- **Selection Outcome:** **`yolo11n`** selected over `yolo11s` due to higher validation class-aware F1 (`0.8638` vs. `0.8453`), `3.5×` smaller weights (`5.25 MB` vs. `18.29 MB`), half peak VRAM (`55.8 MB` vs. `110.6 MB`), and `8.83 ms` validation latency (`10.14 MB` ONNX export also available).

### 2.3 Phase 2: PatchCore Unsupervised Anomaly Detection
- **Methodology:** ImageNet-pretrained `wide_resnet50_2` (`IMAGENET1K_V1`) extracts `layer1` + `layer2` intermediate feature maps on `320×320` RGB inputs, applies `3×3` local neighborhood pooling, and forms uncompressed `768-dim` L2-normalized embeddings (`40×40 = 1,600` patches per board).
- **Normal-Only Memory Bank:** Built exclusively from `773` unique defect-free templates in the training split; reduced via `1.0%` greedy k-center coreset subsampling (`12,368` patches, `18.12 MB` half-precision artifact).
- **Scoring & Semantics:** `k = 9` nearest-neighbor reweighting + `σ = 4.0` Gaussian heatmap smoothing (validation-calibrated image threshold `0.397429`). Flags anomalous visual structure **only** — it does not classify the 6 DeepPCB defect types.

### 2.4 Custom Hybrid Inspection Engine (Experimental)
- Executes **Classical CV + YOLO11n + PatchCore** and correlates overlapping physical defects (`IoU >= 0.25` or center-containment `IoU >= 0.05`) so duplicate detections are merged cleanly while preserving per-detection source tags.
- Validation-calibrated rules retain uncorroborated YOLO detections with `conf >= 0.55` and promote unmatched Classical CV regions only when corroborated by local PatchCore anomaly ratio (`>= 1.15`).
- **Operational Role:** Kept selectable as an experimental audit mode; `YOLO11` remains the recommended default because Hybrid delivers only `+0.34` percentage points higher Class-Aware F1 (`0.9358` vs. `0.9324`) at `~46×` higher latency (`421.47 ms` vs. `9.18 ms`).

---

## 3. PCB Defect Categories

| Domain | Defect / Anomaly Class | Detection Mechanism |
|---|---|---|
| **Bare PCB (Module A)** | `0: open`, `1: short`, `2: mouse_bite`, `3: spur`, `4: pin_hole`, `5: spurious_copper` | **YOLO11n** (supervised), **Classical CV** (dual-polarity + CCA), **Hybrid**; **PatchCore** outputs anomaly score & heatmap |
| **Assembled PCBA (Module B)** | `Missing Component`, `Shifted Component`, `Rotated Component` | **Classical SMT CV** (`Homography + XML ROIs + NCC + Central Moments`) |

---

## 4. Dataset Preparation & Group-Disjoint Splits

### 4.1 DeepPCB Bare PCB Benchmark
- **Source:** [`tangsanli5201/DeepPCB`](https://github.com/tangsanli5201/DeepPCB) (Tang et al., 2019, `arXiv:1902.06197`), `1,500` template–test pairs (`640×640` RGB, `10,013` ground-truth boxes), MIT License.
- **Leakage Audit & Quarantine (`artifacts/manifests/deeppcb_split_manifest.json`):** Because upstream splits share master board layouts/groups between train and test, `168` overlapping upstream test pairs (`1,045` boxes) were quarantined. Verified **`0` shared master group IDs** and **`0` shared template SHA-256 hashes** across Train, Validation, and Strict Test (`split_hash = 2e0201911606dbc92cf2a5773290f6717dc532bd2dd86ed47b74d389d1c0e6b3`, `seed = 42`):

| Split | Image Pairs | GT Boxes | Master Board Groups | Usage Policy |
|---|---:|---:|---|---|
| **Train** | 775 | 5,508 | `group00041`, `13000`, `20085`, `92000` | YOLO11 training & PatchCore (`773` unique normal templates) |
| **Validation** | 200 | 1,185 | `group44000`, `50600`, `77000` | Model selection & threshold calibration |
| **Strict Test** | **332** | **2,095** | `group12000`, `12100`, `12300`, `90100` | Untouched unseen-group benchmark evaluation |
| **Quarantined** | 168 | 1,045 | Overlapping upstream `test.txt` groups | Excluded from generalization evaluation |
| **Legacy Curated Holdout\*** | 25 | 180 | `00041000`–`00041024` (`group00041`) | Preserved Phase 1 `BarePCBEvaluator` check only |

*\*Note: The 25-pair curated holdout shares `group00041` with `Train` and is strictly isolated from Phase 2 generalization metrics.*

### 4.2 Assembled PCBA Benchmark
- **Source:** Enics / NanoNets PCBA Checker (`https://github.com/LalitPradhan/NanoNetsPCBChecker`, MIT License) — `1` reference template (`template_pcba_01.jpg`), `1` defective test board (`test_pcba_01_defective.jpg`, `60` XML component specifications), plus synthetic tolerance validation boards.
- **PCBA Deep Learning Audit:** `PCB-SAID` (Mineo et al., ICCVW 2023) was verified access-restricted, and `1` reference board is insufficient to train PCBA PatchCore or Siamese ROI networks. Both are formally documented as deferred extension interfaces in `app/models/pcba_extensions.py`.

---

## 5. Evaluation Metrics & Quantitative Comparison

### 5.1 Strict Group-Disjoint Test Set (`n = 332` Unseen-Group Pairs, `2,095` GT Boxes, `IoU >= 0.33`)

| Approach | Loc F1 | Class-Aware F1 | Precision | Recall | Mean IoU | Median Latency | Throughput | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Classical CV (Phase 1)** | 0.6791 | 0.3676 | 0.2844 | 0.5193 | 0.6759 | 362.68 ms | 2.8 FPS | Baseline |
| **YOLO11n (`conf=0.45`)** | 0.9417 | **0.9324** | 0.9048 | **0.9618** | 0.8680 | **9.18 ms** | **108.9 FPS** | **Default** |
| **Hybrid (Experimental)** | **0.9451** | **0.9358** | **0.9121** | 0.9609 | **0.8682** | 421.47 ms | 2.2 FPS | Audit Only |

- **YOLO11n COCO Detection Metrics (Strict Test):** `mAP@0.5 = 0.9674`, `mAP@0.5:0.95 = 0.7572`.
- **Hybrid Decision Distribution (Strict Test):** On `332` defective boards: `285 FAIL`, `47 REVIEW`, `0 PASS`; on `50` normal boards: `50 PASS`, `0 FAIL`, `0 REVIEW`.
- **PatchCore Anomaly Screening (`332` normal vs. `332` defective, `thr = 0.397429`):** Image-level `AUROC = 0.7848`, `F1 = 0.6806`, `Precision = 0.7326`, `Sensitivity = 0.6355`, `Specificity = 0.7681`, `Normal FPR = 0.2319`, median latency `21.41 ms` (`46.7 FPS`). *Pixel AUROC / AUPRO are N/A because DeepPCB provides bounding boxes rather than pixel masks.*
- **Legacy Phase 1 Evaluators (Isolated Protocols):**
  - `BarePCBEvaluator` (25 curated pairs, class-agnostic `IoU >= 0.33`, Windows OpenCV `5.0.0.93`): `Localization F1 = 0.8241`, `P = 0.7063`, `R = 0.9889`, `60.2 ms` (WSL OpenCV `5.1.0.95`: `F1 = 0.8090`).
  - `PCBAEvaluator` (60 components): `P = 0.6429`, `R = 0.6429`, `F1 = 0.6429` (`9 TP, 41 TN, 5 FP, 5 FN`).

---

## 6. Installation, Environment & Artifact Setup

### 6.1 Environment Requirements
- **Phase 1 Only (CPU / OpenCV / Streamlit):** Python `3.11+` using `requirements.txt`.
- **Full Phase 1 + Phase 2 (WSL2 Ubuntu + NVIDIA CUDA GPU recommended):** Python `3.12`, PyTorch `>= 2.6.0`, TorchVision `>= 0.21.0`, Ultralytics `>= 8.3.0`, ONNX Runtime `>= 1.19.0` via `requirements-phase2.txt`.

```bash
# Phase 1 + Phase 2 Virtual Environment (WSL2 / Linux)
python3 -m venv ~/.venvs/cv_idi_p2
source ~/.venvs/cv_idi_p2/bin/activate
pip install --upgrade pip
pip install -r requirements-phase2.txt
```

### 6.2 Model Artifact Setup & SHA-256 Verification
Model weights (`.pt`, `.onnx`) and `.npz` memory banks are excluded from Git tracking. On a fresh clone, verify existing artifacts or reproducibly rebuild them via `scripts/setup_artifacts.py`:

```bash
# Verify artifact metadata, versions, and SHA-256 checksums
python scripts/setup_artifacts.py --verify

# Or download DeepPCB and rebuild YOLO11n + PatchCore artifacts from scratch
python scripts/setup_artifacts.py --rebuild-all
```

### 6.3 Launch Application & Verification
```bash
# Launch the 5-page Streamlit AOI Application (offline-ready after artifact setup)
streamlit run main.py --server.port 8501 --server.address 0.0.0.0
# Open http://localhost:8501

# Run full automated test suite
pytest -v

# Run Phase 1 and Phase 2 workflow verification scripts
python scripts/verify_workflow.py
python scripts/verify_phase2.py

# Regenerate the final 10-slide presentation deliverable
python deliverables/presentation_source.py
```

---

## 7. Repository Structure

```
cv_idi/
├── app/
│   ├── config.py                     # Configuration dataclasses & schema defaults
│   ├── acquisition/                  # Multi-source image loader & format/contrast validator
│   ├── preprocessing/                # Gaussian/median filters, CLAHE, Otsu, morphology
│   ├── inspection/                   # Registration, decision arbiter, Bare PCB & PCBA pipelines
│   ├── models/                       # YOLO11 wrapper, PatchCore screener, metadata & PCBA stubs
│   ├── training/                     # Dataset split/prep, YOLO trainer, PatchCore trainer
│   ├── inference/                    # Bare PCB 4-mode router & hybrid correlation engine
│   ├── evaluation/                   # Phase 1 evaluators + strict Phase 2 evaluator
│   ├── reporting/                    # JSON, CSV, and ReportLab PDF generators
│   ├── storage/                      # SQLite persistent inspection audit history
│   └── ui/                           # 5-page Streamlit interface (Dashboard, Bare PCB, PCBA, History, Specs)
├── artifacts/
│   ├── selected_models.json          # Selected YOLO11n & PatchCore provenance + SHA-256 metadata
│   └── manifests/                    # Split manifest, training summaries, Phase 2 evaluation JSON
├── configs/                          # YAML specs for Phase 1, YOLO11, PatchCore & Hybrid routing
├── datasets/                         # Curated sample subsets & XML/TXT metadata
├── deliverables/                     # Final 10-slide presentation (.pptx), source script & QA report
├── docs/                             # Phase 1 & Phase 2 technical architecture, audit & eval docs
├── outputs/                          # Gitkept runtime folders (history DB, intermediate, reports)
├── scripts/                          # Dataset download, prep, training, evaluation & artifact setup
├── tests/                            # 45 automated unit and integration tests
├── LICENSE                           # GNU AGPL-3.0 license
├── NOTICE                            # Third-party attributions & dataset license terms
├── requirements.txt                  # Phase 1 dependencies
└── requirements-phase2.txt           # Full Phase 1 + Phase 2 ML/DL dependencies
```

---

## 8. Deployment Limitations

- **Uploaded Image Scope Only:** Inspects uploaded or curated benchmark image pairs offline; does not provide live industrial camera capture, PLC triggers, conveyor control, or robotic sorting.
- **PCBA Deep Learning & Siamese Deferred:** Retained Classical SMT CV on Module B because available open PCBA data (`1` reference + `1` defective board) is insufficient for deep-learning generalization without inventing pairs.
- **PatchCore False-Positive Rate & Missing Pixel Masks:** Unseen normal boards show a `23.19%` FPR at the calibrated operating threshold, and DeepPCB does not include pixel-level ground-truth masks for pixel AUROC/AUPRO evaluation.
- **Hybrid Compute Overhead:** Combining ORB-RANSAC, OpenCV subtraction, WideResNet-50-2, and YOLO11n runs at `421.47 ms` (`2.2 FPS`) vs. `9.18 ms` (`108.9 FPS`) for standalone YOLO11n.
- **Domain Boundaries:** DeepPCB comprises clean `640×640` binary-pattern board crops; real camera glare, lens distortion, and solder textures require domain-specific industrial calibration.

---

## 9. Licensing & Third-Party Notices

- **Combined Phase 2 Software:** Licensed under **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE) — due to integration with `ultralytics` YOLO11. Exporting to ONNX allows decoupled inference under `onnxruntime` (MIT) if Ultralytics is removed from runtime packaging.
- **PyTorch / TorchVision (`WideResNet-50-2 IMAGENET1K_V1`):** Permissive BSD-style open-source components.
- **DeepPCB Dataset:** MIT License, Copyright (c) 2018 tangsanli5201 (Tang et al., 2019, `arXiv:1902.06197`; upstream README specifies research use).
- **Enics / NanoNets PCBA Benchmark:** MIT License upstream (`LalitPradhan/NanoNetsPCBChecker`); see [NOTICE](NOTICE) for complete third-party terms and attributions.
- **Detailed Phase 2 Documentation:** See [Phase 2 Architecture](docs/PHASE2_ARCHITECTURE.md), [Dataset Audit](docs/PHASE2_DATASET_AUDIT.md), [Training Guide](docs/PHASE2_TRAINING_GUIDE.md), [Deployment Guide](docs/PHASE2_DEPLOYMENT_GUIDE.md), [Phase 2 Evaluation](docs/PHASE2_EVALUATION.md), [Phase 1 vs. Phase 2 Comparison](docs/PHASE1_VS_PHASE2_EVALUATION.md), and [Limitations](docs/PHASE2_LIMITATIONS.md).
