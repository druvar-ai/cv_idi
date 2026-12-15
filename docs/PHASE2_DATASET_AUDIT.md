# Phase 2 Dataset Audit & Licensing Report

**Course:** ACSC502 — Computer Vision  
**Project:** Intelligent PCB Defect Inspection System (Phase 2)  
**Audit Date:** 2026-12-15  

---

## 1. Bare PCB Dataset — DeepPCB

### 1.1 Provenance & Licensing
- **Repository:** `https://github.com/tangsanli5201/DeepPCB`
- **Citation:** Tang, S., He, F., Huang, X., & Yang, J. (2019). *Online PCB Defect Detector on a New PCB Defect Dataset*. arXiv:1902.06197.
- **License File:** MIT License (`Copyright (c) 2018 tangsanli5201`, preserved in `datasets/bare_pcb/metadata/LICENSE.txt` and `datasets/deeppcb_full/LICENSE`).
- **README Attribution / Notice:** The upstream `README.md` additionally includes the author note: *"You can only use this dataset for research purpose."*
- **Repository Distribution Policy:**
  - The 25-pair Phase 1 curated subset (`datasets/bare_pcb/`, `00041000`–`00041024`) and its MIT `LICENSE.txt` remain preserved in the repository.
  - The full 1,500-pair DeepPCB dataset (`datasets/deeppcb_full/`) and converted YOLO dataset (`datasets/yolo_bare_pcb/`) are **excluded from Git tracking** via `.gitignore` and reproduced cleanly via `scripts/download_deeppcb.py` and `scripts/prepare_deeppcb_yolo.py`.

### 1.2 Dataset Inventory & Integrity Audit
Verified directly on the cloned DeepPCB repository (`PCBData/`):
- **Total Pairs:** 1,500 aligned image pairs (`1,500` defect-free `_temp.jpg` templates + `1,500` defective `_test.jpg` boards)
- **Official Splits:**
  - `trainval.txt`: 1,000 pairs (6,873 bounding boxes; 0 missing files; 0 zero-defect test images)
  - `test.txt`: 500 pairs (3,140 bounding boxes; 0 missing files; 0 zero-defect test images)
- **Resolution & Format:** All 3,000 images verified at `640 x 640 x 3` (linear-scan CCD crops, ~48 px/mm, thresholded grayscale stored as 3-channel JPEG).
- **Bounding Box Integrity:**
  - `0` zero-area boxes (`x2 <= x1` or `y2 <= y1`) across all 10,013 annotations.
  - `0` out-of-bounds boxes (`< 0` or `> 640`) across all 10,013 annotations.
- **Duplicate / Overlap Audit:**
  - SHA-256 overlap between `trainval.txt` and `test.txt`: **0** identical images.
  - Within `trainval.txt`, 3 samples (`20085159`, `20085167`, `20085168`) share one template hash (`353ef8530553`). These are deduplicated before fitting PatchCore's normal-only memory bank.
  - All 25 Phase 1 curated samples (`00041000`–`00041024`) originate from `trainval.txt` (`group00041`) and **not** `test.txt`. They are explicitly excluded from Phase 2 training so that Phase 1 vs. Phase 2 comparisons on both the 25-sample curated suite and the 500-sample `test.txt` remain strictly leakage-free.

### 1.3 Annotation Format & Canonical Class Mapping
Raw DeepPCB annotations (`*_not/*.txt`) contain space-separated integers per line: `x1 y1 x2 y2 class_id` (pixel coordinates in `[0, 640]`, `class_id` in `1..6`; `0` is background/unused).

| DeepPCB Raw ID | DeepPCB Name | Phase 1 Classical Name | YOLO11 Class ID | YOLO11 Canonical Name | `trainval.txt` Count | `test.txt` Count |
|---|---|---|---|---|---|---|
| `1` | `open` | `open` | `0` | `open` | 1,283 | 659 |
| `2` | `short` | `short` | `1` | `short` | 1,028 | 478 |
| `3` | `mousebite` | `mousebite` | `2` | `mouse_bite` | 1,379 | 586 |
| `4` | `spur` | `spur` | `3` | `spur` | 1,142 | 483 |
| `6` | `pin-hole` | `pin-hole` | `4` | `pin_hole` | 1,031 | 470 |
| `5` | `copper` | `copper` | `5` | `spurious_copper` | 1,010 | 464 |
| **Total** | — | — | — | **6 classes** | **6,873** | **3,140** |

> **Critical Mapping Note:** DeepPCB raw IDs `5` (`copper`) and `6` (`pin-hole`) swap positions relative to the Phase 2 YOLO canonical order (`4: pin_hole`, `5: spurious_copper`). Conversion scripts enforce this explicit mapping and reject unmapped IDs.

### 1.4 Split Methodology & Data Leakage Prevention (Corrected Group-Disjoint Split)
DeepPCB pairs are grouped by 16k×16k master PCB board (`groupXXXXX`). An audit of DeepPCB's upstream `PCBData/test.txt` (500 pairs) revealed that while `0` image hashes overlap with `trainval.txt`, **168 of the 500 `test.txt` pairs originate from the same 7 master-board groups** present in `trainval.txt` (`82` pairs from `train` groups `00041, 13000, 20085, 92000`; `86` pairs from `val` groups `44000, 50600, 77000`). Only **332 pairs** belong to completely unseen board groups (`group12000`, `group12100`, `group12300`, `group90100`).

To enforce **strict board-group disjointness** (`split_hash=2e0201911606dbc92cf2a5773290f6717dc532bd2dd86ed47b74d389d1c0e6b3`), `prepare_deeppcb_splits()` quarantines those 168 overlapping pairs and guarantees zero shared groups and zero shared SHA-256 hashes across `train`, `val`, and `test`:

| Split | Pairs | Unique Templates | Boxes | Board Groups | Shared Groups w/ Train or Val |
|---|---|---|---|---|---|
| `train` | `775` | `773` | `5,508` | `group00041` (175), `group13000` (198), `group20085` (291), `group92000` (111) | — |
| `val` | `200` | `200` | `1,185` | `group44000` (50), `group50600` (50), `group77000` (100) | `[]` (Disjoint) |
| **`test` (Strict Disjoint)** | **`332`** | **`332`** | **`2,095`** | `group12000` (14), `group12100` (146), `group12300` (98), `group90100` (74) | **`[]` (Disjoint)** |
| `curated_holdout` (Phase 1) | `25` | `25` | `180` | `group00041` (25) | Shares `group00041` w/ `train` (`0` shared hashes); preserved solely for legacy `BarePCBEvaluator` |
| `test_overlapping_groups` (Quarantined) | `168` | `168` | `1,045` | `00041` (21), `13000` (18), `20085` (34), `44000` (50), `50600` (29), `77000` (7), `92000` (9) | Excluded from `test` evaluation to eliminate master-board leakage |

- *PatchCore normal-only train set:* `773` SHA-256-unique `_temp.jpg` templates from `train`. (Note: 3 `train` templates `20085159/167/168` share one blank template hash `353ef8530553`, deduplicated to 1 copy.)
- *PatchCore validation & test sets:* `200` normal + `200` defective on `val`; `332` normal + `332` defective on strictly group-disjoint `test`.

### 1.5 Known Bare PCB Data Limitations
1. **Binarized / Thresholded Imagery:** DeepPCB images are pre-binarized linear-scan CCD crops (`640 x 640`), not raw multi-color/variable-lighting RGB photographs. Models trained on DeepPCB will not generalize directly to unthresholded color PCB photos without domain adaptation or retraining.
2. **No Pixel Segmentation Masks:** DeepPCB provides axis-aligned bounding boxes only (`x1, y1, x2, y2`), **no pixel-level defect segmentation masks**. Consequently, **PatchCore pixel-level AUROC and AUPRO cannot be computed directly** against true pixel masks; only image-level AUROC, precision/recall/FPR, and box-overlap localization proxies (e.g., bounding-box hit rate / anomaly energy inside GT boxes) can be measured.
3. **Augmented Defects on Tested Boards:** Per DeepPCB's paper/README, tested images include artificially synthesized defects following real PCB defect morphologies (~3–12 defects per 640×640 tile), and all 1,500 `_test.jpg` images contain at least one defect (normal boards come strictly from `_temp.jpg`).

---

## 2. Assembled PCB (PCBA) Dataset — Enics / NanoNets Benchmark

### 2.1 Provenance & Licensing
- **Repository:** `https://github.com/LalitPradhan/NanoNetsPCBChecker`
- **License:** MIT License (`LICENSE` in upstream repository; previously documented in `datasets/assembled_pcb/metadata/dataset_info.json` as an open academic benchmark).
- **Local Files in `datasets/assembled_pcb/`:**
  - `templates/template_pcba_01.jpg` (1 defect-free reference board, `3840 x 2748` RGB)
  - `annotations/template_pcba_01.xml` (Pascal VOC XML with 60 named component bounding boxes and `<rotated>` flag)
  - `images/test_pcba_01_defective.jpg` (1 defective test board, `3840 x 2748` RGB)
  - `annotations/test_pcba_01_defective.xml` (59 objects: 1 missing `53_ac`, 2 rotated `47_n, 48_n`, 11 shifted >20 px, 46 nominal)
  - `images/test_pcba_err_{10.10,14.14,20.20,25.25,30.30}.jpg` (5 unannotated perturbation/error boards of the same PCB layout)

### 2.2 Feasibility Findings for PCBA Deep Learning (PatchCore & Siamese)
- **PCBA PatchCore Feasibility:** **Infeasible / Insufficient Data.** Only **1** independent defect-free board image (`template_pcba_01.jpg`) exists in the dataset (even upstream `NanoNetsPCBChecker` contains only `1.jpg` as its sole defect-free board, with `1.1.jpg` and `errors/*.jpg` all representing defective variants of that single board). Training a PatchCore memory bank on a single board cannot capture normal manufacturing appearance variation across independent boards/lighting/component lots.
- **Siamese Component Comparison Feasibility:** **Infeasible / Insufficient Data.** Only **1** annotated template-test board pair (`template_pcba_01.xml` vs. `test_pcba_01_defective.xml`, 59 paired components + 1 missing component) exists; the 40+ `errors/*.jpg` images upstream have no XML annotations. Splitting 59 ROIs from the exact same PCB instance into train/val/test would severely overfit to one board's background and component set without demonstrating real cross-board generalization.
- **Engineering Decision:** Preserve the Phase 1 classical PCBA pipeline (`PCBAInspectionPipeline`), document these verified dataset limitations, and implement clean extension interfaces (`BasePCBAAnomalyDetector`, `BaseComponentComparator`) for future multi-board PCBA datasets without fabricating labels or claiming an untrained PCBA DL model.

---

## 3. Dependency Licensing & Distribution Review

| Package / Asset | Version (WSL Env) | License | Distribution / Deployment Impact |
|---|---|---|---|
| `ultralytics` | `8.4.239` | **AGPL-3.0** | Copyleft trigger for distributed apps and network services (e.g. Streamlit web UI) importing `ultralytics`. Academic use does **not** exempt AGPL-3.0 obligations. |
| `torch` / `torchvision` | `2.15.0+cu132` / `0.29.2` | **BSD-3-Clause / Apache-2.0** | Permissive; notice retention only. |
| `scikit-learn` | `1.10.0` | **BSD-3-Clause** | Permissive. |
| `onnx` / `onnxruntime` | `1.23.2` / `1.32.0` | **Apache-2.0 / MIT** | Permissive runtime alternative for exported `.onnx` models. |
| `opencv-python` / `streamlit` | `5.1.0.95` / `1.68.0` | **Apache-2.0** | Permissive. |
| DeepPCB Dataset | 1,500 pairs | **MIT + Research Note** | Permissive MIT license; upstream README requests research-only usage. Not committed in bulk; downloaded via script. |
| NanoNets PCBA Dataset | Curated subset | **MIT** | Permissive MIT license in upstream repo. |

### Compliant Public Repository Choice
Because `https://github.com/druvar-ai/cv_idi` is an open-source public GitHub repository publishing the complete source code:
1. The repository adopts **AGPL-3.0** compliance for the integrated Phase 2 system (explicit `LICENSE` / `NOTICE` documenting `ultralytics` AGPL-3.0 alongside MIT third-party attributions).
2. In addition, the YOLO artifact exporter produces **ONNX** exports alongside `.pt` weights so downstream deployments requiring permissive runtime-only dependencies can run inference via `onnxruntime` (MIT) without importing `ultralytics` at runtime.
