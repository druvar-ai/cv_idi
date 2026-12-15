# Phase 1 vs. Phase 2 Comparative Evaluation

**Course:** ACSC502 — Computer Vision  
**Evaluation Protocol:** All Bare PCB methods were evaluated on identical held-out DeepPCB board IDs (`test`: 500 pairs / 3,140 defects; `test_unseen_groups`: 332 pairs from 4 unseen board groups; `curated_holdout`: 25 Phase 1 curated pairs) on the same machine (`RTX 4060 Laptop GPU` + WSL2 CPU). Phase 1's original evaluators (`BarePCBEvaluator`, `PCBAEvaluator`) were preserved unmodified.

---

## 1. Preserved Phase 1 Baseline Metrics

- **Phase 1 `BarePCBEvaluator` (25 curated pairs, `IoU >= 0.33`):**
  - Class-agnostic localization: `TP=178, FP=74, FN=2`, `Precision=0.7063`, `Recall=0.9889`, `F1=0.8241`, `Mean IoU=0.7090` (Windows baseline latency: `60.2 ms`; WSL DrvFS evaluator latency: `413.4 ms` incl. disk I/O).
  - Per-class recall weaknesses: `mousebite=0.000` (`0/38`), `open=0.429` (`P=0.240`), `pin-hole` precision `0.312`.
- **Phase 1 `PCBAEvaluator` (1 template vs 1 defective PCBA, 60 components):**
  - `TP=9, FP=5, TN=41, FN=5`, `Precision=0.6429`, `Recall=0.6429`, `F1=0.6429`.

---

## 2. Side-by-Side Bare PCB Comparison (`test` — 500 Held-Out Pairs, 3,140 GT Boxes)

> **Metric Compatibility Note:** YOLO11 and Classical CV produce discrete bounding-box detections with class labels (`mAP`, `Precision/Recall/F1` at `IoU >= 0.33`). PatchCore produces continuous image-level anomaly scores and heatmaps (`Image AUROC`, `FPR`, operating-threshold `P/R/F1`). Incompatible metrics are reported in separate columns rather than conflated.

| Method / Mode | Reference Required? | Loc Precision | Loc Recall | Loc F1 | Class-Aware P | Class-Aware R | Class-Aware F1 | Mean IoU | Median Latency | Normal-Board Behavior (50 boards) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Phase 1 Classical CV** | Yes (Golden Template) | `0.5843` | `0.9452` | `0.7221` | `0.3224` | `0.5217` | `0.3985` | `0.6786` | `209.34 ms` (`4.8 FPS`) | `0.00` FPR (`50/50 PASS`) |
| **Phase 2 YOLO11n** | **No** | **`0.9056`** | `0.9627` | **`0.9333`** | **`0.8928`** | `0.9490` | **`0.9200`** | **`0.8649`** | **`8.27 ms`** (`120.9 FPS`) | Supervised box detector (no negative training imgs) |
| **Phase 2 Hybrid (CV + YOLO11n + PatchCore)** | Optional (Used here) | `0.5956` | **`0.9917`** | `0.7443` | `0.5786` | **`0.9634`** | `0.7230` | `0.8582` | `278.28 ms` (`3.3 FPS`) | **`0` false FAIL** (`12 PASS, 38 REVIEW`) |

### PatchCore Standalone Summary (`test` — 500 Normal + 500 Defective Images)
- **Reference Required?** No (trained on normal templates only).
- **Image-Level AUROC:** `0.8137` (`0.7848` on unseen board groups, `0.8589` on `val`).
- **Operating Metrics @ thr=`0.397429`:** Precision `0.7461`, Recall `0.6640`, F1 `0.7026`, Normal FPR `0.2260`.
- **Median Latency:** `21.45 ms` (`46.6 FPS`).

---

## 3. Per-Class F1 Comparison (`test` — 500 Pairs, `IoU >= 0.33`)

| Defect Class | Phase 1 Classical CV F1 | Phase 2 YOLO11n F1 | Phase 2 Hybrid F1 | Classical -> YOLO11n Gain |
|---|---|---|---|---|
| `open` | `0.2351` (`P=0.2022, R=0.2807`) | **`0.9260`** (`P=0.9130, R=0.9393`) | `0.6345` (`R=0.9469`) | **`+0.6909`** |
| `short` | `0.2888` (`P=0.1945, R=0.5607`) | **`0.8682`** (`P=0.8425, R=0.8954`) | `0.4600` (`R=0.9498`) | **`+0.5794`** |
| `mouse_bite` | `0.0505` (`P=0.0857, R=0.0358`) | **`0.9320`** (`P=0.9065, R=0.9590`) | `0.9109` (`R=0.9590`) | **`+0.8815`** |
| `spur` | `0.5946` (`P=0.5570, R=0.6377`) | **`0.9439`** (`P=0.9478, R=0.9400`) | `0.8807` (`R=0.9627`) | **`+0.3493`** |
| `pin_hole` | `0.4280` (`P=0.2842, R=0.8660`) | **`0.9123`** (`P=0.8495, R=0.9851`) | `0.6900` (`R=0.9872`) | **`+0.4843`** |
| `spurious_copper` | `0.8795` (`P=0.8061, R=0.9677`) | **`0.9342`** (`P=0.8937, R=0.9784`) | `0.8855` (`R=0.9914`) | **`+0.0547`** |
| **Overall Class-Aware F1** | **`0.3985`** | **`0.9200`** | **`0.7230`** | **`+0.5215`** |

---

## 4. Curated Phase 1 Holdout (`curated_holdout` — 25 Pairs, Excluded from Training)

| Pipeline | Class-Aware Precision | Class-Aware Recall | Class-Aware F1 | Localization Recall |
|---|---|---|---|---|
| Classical CV | `0.4264` | `0.6278` | `0.5079` | `1.0000` |
| YOLO11n | **`0.8689`** | **`0.9944`** | **`0.9275`** | `0.9944` |
| Hybrid | `0.6545` | **`1.0000`** | `0.7912` | **`1.0000`** |

---

## 5. Key Engineering Insights & Honest Trade-Offs

1. **Fine-Grained Classification Breakthrough:** Phase 1 Classical CV already had strong localization recall (`94.5%` on `test`), but heuristic geometric thresholds collapsed on fine-grained categorization (`mouse_bite` F1 = `0.0505`, `open` F1 = `0.2351`, overall class-aware F1 = `0.3985`). YOLO11n raised overall class-aware F1 to **`0.9200`** (`+0.5215`) and `mouse_bite` F1 to **`0.9320`**, while cutting median latency by **25x** (`209.3 ms` -> `8.27 ms`).
2. **Why Hybrid Has Higher Recall (`99.17%`) but Lower Precision (`0.5956`) than Standalone YOLO11n (`0.9056`):**
   - Classical CV generates `2,112` localization false positives on `test` due to minor ORB-RANSAC sub-pixel registration edge artifacts. Hybrid preserves uncorroborated large Classical detections (`area >= 120 px`) or PatchCore-supported Classical detections so no real defect is silently dropped (`Recall = 99.17%` localization, `96.34%` class-aware; **0** defective boards missed out of `500`), at the cost of inheriting some Classical FPs (`Precision = 0.5786`).
   - On defect-free normal boards (`50` pairs), Hybrid's reference-disagreement guard routes zero-subtraction-defect boards with AI alerts to **`REVIEW`** (`12 PASS, 0 FAIL, 38 REVIEW`), achieving **0% false rejects (`FAIL`)** while retaining full safety.
3. **Value of Normal-Only PatchCore:** Without seeing any defect labels during training, PatchCore achieves `0.8137` image AUROC on `test` and provides continuous anomaly heatmaps + corroborating evidence in Hybrid mode. However, because it inspects without a golden reference template, it exhibits higher normal-board FPR (`0.2260`) than paired template subtraction (`0.000`).
4. **PCBA Preservation:** Because the available PCBA dataset contains only 1 defect-free board and 1 annotated defective pair, Phase 1 Classical PCBA inspection (`PCBAInspectionPipeline`) remains the sole active PCBA engine, avoiding unsupported deep-learning claims.
