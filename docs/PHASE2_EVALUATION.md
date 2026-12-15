# Phase 2 Model Evaluation Report

**Course:** ACSC502 — Computer Vision  
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM), WSL2 Ubuntu, Python 3.12.11, PyTorch `2.15.0+cu132`  
**Dataset Split Manifest:** `artifacts/manifests/deeppcb_split_manifest.json` (`split_hash=e68d476efa20527c2fbe32271a00789a861401108039f9dd5fe1259acff3c5ca`)

---

## 1. YOLO11 Candidate Comparison & Model Selection (`val` Split)

Evaluated on the strictly group-disjoint `val` split (`200` images, `1,185` defect boxes across `group44000`, `group50600`, `group77000`, never seen during training):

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
| **Median / Mean Latency** | **`7.88 ms`** (at selection) / `9.65 ms` | `8.05–8.21 ms` / `8.50 ms` |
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

`conf=0.45` was selected to keep recall above `90%` on unseen boards while eliminating `41.1%` of false positives relative to `0.25`.

---

## 2. Selected YOLO11n Evaluation on Untouched Held-Out `test` Set

### 2.1 Aggregate Metrics (`500` images, `3,140` GT boxes; plus `332` Unseen-Group Subset)
| Split | mAP@0.5 | mAP@0.5:0.95 | Loc F1 | Class-Aware P | Class-Aware R | Class-Aware F1 | Mean IoU | Median Latency | FPS |
|---|---|---|---|---|---|---|---|---|---|
| `test` (500 imgs) | `0.9610` | `0.7478` | `0.9333` | `0.8928` | `0.9490` | `0.9200` | `0.8649` | `8.27 ms` | `120.9` |
| `test_unseen_groups` (332 imgs) | — | — | `0.9417` | `0.9048` | `0.9618` | `0.9324` | `0.8680` | `8.10 ms` | `123.5` |
| `curated_holdout` (25 imgs) | — | — | `0.9275` | `0.8689` | `0.9944` | `0.9275` | `0.8844` | `10.62 ms` | `94.1` |

### 2.2 Per-Class Performance (`test`, `500` images)
| Class | GT | Pred | TP | Precision | Recall | F1 | AP@0.5 |
|---|---|---|---|---|---|---|---|
| `open` | 659 | 678 | 619 | `0.9130` | `0.9393` | `0.9260` | `0.9670` |
| `short` | 478 | 508 | 428 | `0.8425` | `0.8954` | `0.8682` | `0.8976` |
| `mouse_bite` | 586 | 620 | 562 | `0.9065` | `0.9590` | `0.9320` | `0.9738` |
| `spur` | 483 | 479 | 454 | `0.9478` | `0.9400` | `0.9439` | `0.9673` |
| `pin_hole` | 470 | 545 | 463 | `0.8495` | `0.9851` | `0.9123` | `0.9857` |
| `spurious_copper` | 464 | 508 | 454 | `0.8937` | `0.9784` | `0.9342` | `0.9746` |

### 2.3 Confusion Matrix (`test`, rows = GT, cols = Predicted; last row/col = Background FP / Missed FN)
```
Labels: [open, short, mouse_bite, spur, pin_hole, spurious_copper, bg/missed]
open:            [619,   1,  15,   0,   0,   6,  18]
short:           [  0, 428,   0,   0,   4,   1,  45]
mouse_bite:      [  1,   0, 562,   1,   3,   0,  19]
spur:            [  0,   0,   2, 454,   1,   2,  24]
pin_hole:        [  0,   1,   2,   0, 463,   0,   4]
spurious_copper: [  0,   1,   0,   2,   0, 454,   7]
bg_FP:           [ 58,  77,  39,  22,  74,  45,   0]
```

---

## 3. PatchCore Normal-Only Evaluation

### 3.1 Feature Hierarchy Ablation & Coreset Ratio Benchmarking (`val` Split)
- **Feature Hierarchy Discovery:** Standard MVTec-style `["layer2", "layer3"]` at `256x256` achieved only `0.5930` validation AUROC because stride-16 `layer3` features blur small 15–40 px PCB trace defects. Switching to finer-stride `["layer2", "layer1"]` (`768`-dim uncompressed) at `320x320` improved validation AUROC to **`0.8589`** (`+0.2659`).
- **Coreset Subsampling Benchmark (`773` normal templates, `1,236,800` raw patches):**

| Coreset Ratio | Coreset Patches | Bank File Size | Val Image AUROC | Val F1 | Val Precision | Val Recall | Val Normal FPR | Val Median Latency |
|---|---|---|---|---|---|---|---|---|
| `0.025` | 30,920 | `45.29 MB` | `0.8569` | `0.8068` | — | — | `0.4050` | `46.00 ms` |
| `0.015` | 18,552 | `27.18 MB` | `0.8470` | `0.7911` | — | — | `0.3600` | `36.91 ms` |
| **`0.010` (Selected)** | **12,368** | **`18.12 MB`** | **`0.8589`** | **`0.8098`** | **`0.7328`** | **`0.9050`** | **`0.3300`** | **`33.59 ms`** |

Selected operating threshold calibrated on `val`: `0.397429`.

### 3.2 Held-Out PatchCore Results
| Split | Normal / Defective Imgs | Image AUROC | Precision @ Thr | Recall @ Thr | F1 @ Thr | Normal FPR | Peak-Near-GT Rate | GT/BG Map Ratio | Median Latency |
|---|---|---|---|---|---|---|---|---|---|
| `val` | 200 / 200 | `0.8589` | `0.7328` | `0.9050` | `0.8098` | `0.3300` | `0.7900` | `1.446x` | `21.66 ms` (`46.2 FPS`) |
| `test` | 500 / 500 | `0.8137` | `0.7461` | `0.6640` | `0.7026` | `0.2260` | `0.6820` | `1.277x` | `21.45 ms` (`46.6 FPS`) |
| `test_unseen_groups` | 332 / 332 | `0.7848` | `0.7326` | `0.6355` | `0.6806` | `0.2319` | `0.6114` | `1.241x` | `21.20 ms` (`47.2 FPS`) |
| `curated_holdout` | 25 / 25 | `0.7656` | `0.6897` | `0.8000` | `0.7407` | `0.3600` | `0.5600` | `1.296x` | `21.76 ms` (`46.0 FPS`) |

> **Pixel-Level Metric Note:** DeepPCB provides bounding boxes only (no pixel segmentation masks), so pixel-level AUROC and AUPRO cannot be computed. Localization is measured instead via peak-within-16px-of-GT-box rate and mean anomaly intensity ratio inside GT boxes vs. background.
