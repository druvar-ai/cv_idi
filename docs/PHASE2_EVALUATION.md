# Phase 2 Model Evaluation Report (Strict Group-Disjoint Protocol)

**Course:** ACSC502 — Computer Vision  
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM), WSL2 Ubuntu, Python 3.12.11, PyTorch `2.15.0+cu132`  
**Dataset Split Manifest:** `artifacts/manifests/deeppcb_split_manifest.json` (`split_hash=2e0201911606dbc92cf2a5773290f6717dc532bd2dd86ed47b74d389d1c0e6b3`)

---

## 1. YOLO11 Candidate Comparison & Model Selection (`val` Split)

Evaluated on the strictly group-disjoint `val` split (`200` images, `1,185` defect boxes across `group44000`, `group50600`, `group77000`):

| Metric | `YOLO11n` (`conf=0.45`) | `YOLO11s` (`conf=0.45`) |
|---|---|---|
| **Ultralytics mAP@0.5** | `0.9116` | `0.9202` |
| **Ultralytics mAP@0.5:0.95** | `0.6902` | `0.7119` |
| **Ultralytics Precision / Recall** | `0.8825` / `0.8667` | `0.9050` / `0.8615` |
| **Class-Aware Precision (IoU ≥ 0.33)** | **`0.8244`** | `0.7837` |
| **Class-Aware Recall (IoU ≥ 0.33)** | `0.9072` | **`0.9173`** |
| **Class-Aware F1 (IoU ≥ 0.33)** | **`0.8638`** (`TP=1075, FP=229, FN=110`) | `0.8453` (`TP=1087, FP=300, FN=98`) |
| **Localization-Agnostic F1** | **`0.8927`** | `0.8748` |
| **Mean Matched IoU** | `0.8569` | `0.8627` |
| **Median Latency** | **`8.83 ms`** (`113.2 FPS`) | `8.06 ms` (`124.1 FPS`) |
| **Checkpoint Size (`best.pt` / `best.onnx`)** | **`5.25 MB`** / `10.14 MB` | `18.29 MB` / `36.14 MB` |
| **Peak Inference VRAM** | **`55.8 MB`** | `110.6 MB` |

**Selected Model:** `yolo11n_bare_pcb` (`artifacts/yolo11n_bare_pcb/best.pt`).  
**Selection Rationale:** `YOLO11n` is within `0.0086` mAP@0.5 of `YOLO11s` while achieving **higher operating class-aware F1** (`0.8638` vs `0.8453`, 71 fewer false positives), **3.5x smaller model footprint** (`5.25 MB` vs `18.29 MB`), and **half the peak inference VRAM** (`55.8 MB` vs `110.6 MB`).

### YOLO11n Validation Confidence Calibration (`val`, `200` images)
| Confidence Threshold | TP | FP | FN | Class-Aware Precision | Class-Aware Recall | Class-Aware F1 |
|---|---|---|---|---|---|---|
| `0.25` | 1,099 | 389 | 86 | `0.7386` | `0.9274` | `0.8223` |
| `0.30` | 1,095 | 340 | 90 | `0.7631` | `0.9241` | `0.8359` |
| `0.35` | 1,090 | 298 | 95 | `0.7853` | `0.9198` | `0.8473` |
| `0.40` | 1,081 | 261 | 104 | `0.8055` | `0.9122` | `0.8556` |
| **`0.45` (Selected)** | **1,075** | **229** | **110** | **`0.8244`** | **`0.9072`** | **`0.8638`** |
| `0.50` | 1,067 | 196 | 118 | `0.8448` | `0.9004` | `0.8717` |

---

## 2. Selected YOLO11n Evaluation on Strictly Group-Disjoint `test` Set

### 2.1 Aggregate Metrics (`332` Unseen-Board Pairs, `2,095` GT Boxes)
| Split | mAP@0.5 | mAP@0.5:0.95 | Loc F1 | Class-Aware P | Class-Aware R | Class-Aware F1 | Mean IoU | Median Latency | FPS |
|---|---|---|---|---|---|---|---|---|---|
| **`test` (332 strict unseen)** | **`0.9674`** | **`0.7572`** | **`0.9417`** | **`0.9048`** | **`0.9618`** | **`0.9324`** | **`0.8680`** | **`9.18 ms`** | **`108.9`** |
| `curated_holdout` (25 imgs) | — | — | `0.9275` | `0.8689` | `0.9944` | `0.9275` | `0.8844` | `10.62 ms` | `94.1` |

### 2.2 Per-Class Performance (`test`, `332` strict unseen pairs)
| Class | GT | Pred | TP | Precision | Recall | F1 | AP@0.5 |
|---|---|---|---|---|---|---|---|
| `open` | 447 | 437 | 422 | `0.9657` | `0.9441` | `0.9548` | `0.9797` |
| `short` | 318 | 348 | 282 | `0.8103` | `0.8868` | `0.8468` | `0.8778` |
| `mouse_bite` | 376 | 397 | 370 | `0.9320` | `0.9840` | `0.9573` | `0.9867` |
| `spur` | 313 | 313 | 303 | `0.9681` | `0.9681` | `0.9681` | `0.9853` |
| `pin_hole` | 325 | 380 | 324 | `0.8526` | `0.9969` | `0.9191` | `0.9933` |
| `spurious_copper` | 316 | 352 | 314 | `0.8920` | `0.9937` | `0.9401` | `0.9818` |

### 2.3 Confusion Matrix (`test`, `332` pairs; rows = GT, cols = Predicted; last row/col = Background FP / Missed FN)
```
Labels: [open, short, mouse_bite, spur, pin_hole, spurious_copper, bg/missed]
open:            [422,   0,  11,   0,   0,   2,  12]
short:           [  0, 282,   0,   0,   3,   1,  32]
mouse_bite:      [  0,   0, 370,   0,   1,   0,   5]
spur:            [  0,   0,   0, 303,   0,   1,   9]
pin_hole:        [  0,   0,   1,   0, 324,   0,   0]
spurious_copper: [  0,   0,   0,   0,   0, 314,   2]
bg_FP:           [ 15,  66,  15,  10,  52,  34,   0]
```

---

## 3. PatchCore Normal-Only Calibration & Evaluation

PatchCore outputs **image-level anomaly scores and class-agnostic spatial localization heatmaps**, not semantic defect class labels.

### 3.1 Feature Hierarchy & Coreset Benchmarking (`val` Split)
- Switching from MVTec-style `["layer2", "layer3"]` (`256x256`) to finer-stride `["layer2", "layer1"]` (`320x320`, `768`-dim) raised `val` AUROC from `0.5930` to `0.8589`.
- Coreset subsampling across `773` normal templates (`1,236,800` raw patches):
  - `0.025` (`30,920` patches, `45.29 MB`): `AUROC=0.8569`, `F1=0.8068`, `FPR=0.405`, `46.00 ms`
  - `0.015` (`18,552` patches, `27.18 MB`): `AUROC=0.8470`, `F1=0.7911`, `FPR=0.360`, `36.91 ms`
  - **`0.010` (`12,368` patches, `18.12 MB`, Selected)**: `AUROC=0.8589`, `F1=0.8098`, `FPR=0.330`, `33.59 ms`

### 3.2 Validation Threshold Trade-Off Curve (`val`, `200` Normal + `200` Defective)
| Threshold | Sensitivity (Recall) | Specificity | Normal FPR | Precision | F1 |
|---|---|---|---|---|---|
| **`0.39743` (Selected, F1-opt)** | **`0.9050`** | **`0.6700`** | **`0.3300`** | **`0.7328`** | **`0.8098`** |
| `0.40982` | `0.8300` | `0.7500` | `0.2500` | `0.7685` | `0.7981` |
| `0.41580` | `0.7650` | `0.8000` | `0.2000` | `0.7927` | `0.7786` |
| `0.42725` | `0.6450` | `0.8500` | `0.1500` | `0.8113` | `0.7187` |
| `0.43681` | `0.5450` | `0.9000` | `0.1000` | `0.8450` | `0.6626` |
| `0.46133` | `0.3200` | `0.9500` | `0.0500` | `0.8649` | `0.4672` |

Because PatchCore operates **without a paired golden template** on unseen board designs, novel normal copper layouts yield patch distances up to `~0.42`, creating an inherent sensitivity–specificity trade-off. Tightening the threshold to cut normal FPR below `15%` drops defect sensitivity below `65%`. The F1-optimal threshold `0.397429` preserves high screening sensitivity (`90.5%` on `val`).

### 3.3 Held-Out PatchCore Results (@ `threshold=0.397429`)
| Split | Normal / Defective Imgs | Image AUROC | Sensitivity (Recall) | Specificity | Precision | F1 | Normal FPR | Counts `(TP/FP/TN/FN)` | Peak-Near-GT Rate | Median Latency |
|---|---|---|---|---|---|---|---|---|---|---|
| `val` | 200 / 200 | `0.8589` | `0.9050` | `0.6700` | `0.7328` | `0.8098` | `0.3300` | `181 / 66 / 134 / 19` | `0.7900` | `21.73 ms` (`46.0 FPS`) |
| **`test` (strict)** | **332 / 332** | **`0.7848`** | **`0.6355`** | **`0.7681`** | **`0.7326`** | **`0.6806`** | **`0.2319`** | **`211 / 77 / 255 / 121`** | **`0.6114`** | **`21.41 ms` (`46.7 FPS`)** |
| `curated_holdout` | 25 / 25 | `0.7656` | `0.8000` | `0.6400` | `0.6897` | `0.7407` | `0.3600` | `20 / 9 / 16 / 5` | `0.5600` | `21.34 ms` (`46.9 FPS`) |

> **Note:** On the earlier unquarantined 500-image `test.txt` (before removing the 168 overlapping master-board pairs), PatchCore measured `0.8137` AUROC (`22.60%` FPR). Removing those 168 overlapping pairs shows the true leak-free unseen-board generalization is `0.7848` AUROC (`23.19%` FPR). Pixel-level AUROC and AUPRO are not computable because DeepPCB provides bounding boxes only.
