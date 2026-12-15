# Phase 1 vs. Phase 2 Comparative Evaluation

**Course:** ACSC502 — Computer Vision  
**Evaluation Protocol:** All Bare PCB pipelines were evaluated on the exact same **strictly group-disjoint** held-out splits (`test`: `332` pairs / `2,095` defects across `group12000, group12100, group12300, group90100`; `curated_holdout`: `25` Phase 1 pairs / `180` defects) using greedy 1-to-1 bounding-box matching at `IoU >= 0.33` on the same machine (`RTX 4060 Laptop GPU` + WSL2). Phase 1 evaluators (`BarePCBEvaluator`, `PCBAEvaluator`) were preserved unmodified.

---

## 1. Reconciliation of Phase 1 Baseline F1 Metrics

Different F1 values reported across Phase 1 and Phase 2 correspond to distinct datasets and matching criteria:

| Phase 1 F1 Value | Dataset / Split | Matching Criterion | Exact Breakdown |
|---|---|---|---|
| **`0.8241`** | Curated 25 pairs (`datasets/bare_pcb/`, Windows OpenCV `5.0.0.93`) | **Localization-Agnostic** (`BarePCBEvaluator`, `IoU >= 0.33`, ignores wrong defect class) | `TP=178, FP=74, FN=2, P=0.7063, R=0.9889` (`0.8090` in WSL OpenCV `5.1.0.95` with `TP=180, FP=85, FN=0`) |
| **`0.7221`** | Unquarantined 500-pair `test.txt` (`3,140` boxes) | **Localization-Agnostic** (`IoU >= 0.33`, ignores wrong defect class) | `TP=2968, FP=2112, FN=172, P=0.5843, R=0.9452` |
| **`0.3985`** | Unquarantined 500-pair `test.txt` (`3,140` boxes) | **Class-Aware** (`IoU >= 0.33` AND `pred_class == gt_class`) | `TP=1638, FP=3442, FN=1502, P=0.3224, R=0.5217` |
| **`0.6791` / `0.3676`** | **Strict Group-Disjoint 332-pair `test`** (`2,095` boxes) | **Loc-Agnostic (`0.6791`)** / **Class-Aware (`0.3676`)** | Loc: `TP=2010, FP=1815, FN=85`; Class-Aware: `TP=1088, FP=2737, FN=1007` |

- **Preserved Phase 1 `PCBAEvaluator` (1 template vs 1 defective PCBA, 60 components):** `TP=9, FP=5, TN=41, FN=5, P=0.6429, R=0.6429, F1=0.6429`.

---

## 2. Side-by-Side Bare PCB Comparison (`test` — `332` Strictly Group-Disjoint Pairs, `2,095` GT Boxes)

| Method / Mode | Reference Required? | Loc Precision | Loc Recall | Loc F1 | Class-Aware P | Class-Aware R | Class-Aware F1 | Mean IoU | Median Latency | Normal-Board Decisions (50 pairs) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Phase 1 Classical CV** | Yes (Golden Template) | `0.5255` | `0.9594` | `0.6791` | `0.2844` | `0.5193` | `0.3676` | `0.6759` | `362.68 ms` (`2.8 FPS`) | `0.00` FPR (`50/50 PASS`) |
| **Phase 2 YOLO11n (Recommended)** | **No** | `0.9138` | **`0.9714`** | `0.9417` | `0.9048` | **`0.9618`** | `0.9324` | `0.8680` | **`9.18 ms`** (`108.9 FPS`) | Supervised box detector |
| **Phase 2 Hybrid (Experimental)** | Optional (Used here) | **`0.9212`** | `0.9704` | **`0.9451`** | **`0.9121`** | `0.9609` | **`0.9358`** | **`0.8682`** | `421.47 ms` (`2.2 FPS`) | **`50 PASS / 0 FAIL / 0 REVIEW`** |

### PatchCore Standalone Summary (`test` — `332` Normal + `332` Defective Images)
- **Reference Required?** No (normal-only templates).
- **Image-Level AUROC:** `0.7848` (`0.8589` on `val`).
- **Operating Metrics @ thr=`0.397429`:** Sensitivity `0.6355`, Specificity `0.7681`, Precision `0.7326`, F1 `0.6806`, Normal FPR `0.2319`.
- **Median Latency:** `21.41 ms` (`46.7 FPS`).

---

## 3. Per-Class F1 Comparison (`test` — `332` Strict Unseen Pairs, `IoU >= 0.33`)

| Defect Class | Phase 1 Classical CV F1 | Phase 2 YOLO11n F1 | Phase 2 Hybrid F1 | Classical -> YOLO11n Gain |
|---|---|---|---|---|
| `open` | `0.1815` (`P=0.1527, R=0.2237`) | **`0.9548`** (`P=0.9657, R=0.9441`) | `0.9482` | **`+0.7733`** |
| `short` | `0.2213` (`P=0.1426, R=0.4937`) | `0.8468` (`P=0.8103, R=0.8868`) | **`0.8633`** | **`+0.6255`** |
| `mouse_bite` | `0.0285` (`P=0.0432, R=0.0213`) | `0.9573` (`P=0.9320, R=0.9840`) | **`0.9610`** | **`+0.9288`** |
| `spur` | `0.5889` (`P=0.5118, R=0.6933`) | `0.9681` (`P=0.9681, R=0.9681`) | **`0.9727`** | **`+0.3792`** |
| `pin_hole` | `0.4146` (`P=0.2700, R=0.8923`) | **`0.9191`** (`P=0.8526, R=0.9969`) | `0.9153` | **`+0.5045`** |
| `spurious_copper` | `0.9003` (`P=0.8187, R=1.0000`) | `0.9401` (`P=0.8920, R=0.9937`) | **`0.9486`** | **`+0.0398`** |
| **Overall Class-Aware F1** | **`0.3676`** | **`0.9324`** | **`0.9358`** | **`+0.5648`** |

---

## 4. Curated Holdout (`25` Pairs, Preserved Phase 1 Benchmark)

| Pipeline | Loc F1 | Class-Aware Precision | Class-Aware Recall | Class-Aware F1 | Normal-Board Decisions (25 pairs) |
|---|---|---|---|---|---|
| Classical CV | `0.8090` | `0.4264` | `0.6278` | `0.5079` | `25 PASS / 0 FAIL` |
| YOLO11n | **`0.9275`** | **`0.8689`** | **`0.9944`** | **`0.9275`** | Supervised box detector |
| Hybrid | `0.9251` | `0.8647` | **`0.9944`** | `0.9251` | `24 PASS / 0 FAIL / 1 REVIEW` |

---

## 5. Key Engineering Findings

1. **Class-Aware Accuracy Leap:** Classical CV's heuristic morphological rules struggle with semantic classification on unseen boards (`class-aware F1 = 0.3676`, `mouse_bite F1 = 0.0285`). `YOLO11n` lifts class-aware F1 to **`0.9324`** (`+0.5648`) at **`9.18 ms`** median latency (`39x` faster than Classical CV on the same hardware).
2. **Validation-Calibrated Hybrid Refinement:** Filtering uncorroborated `0.45–0.55` YOLO boxes when aligned Classical subtraction finds no local difference, suppressing uncorroborated Classical ORB edge-jitter noise (`cv_only_patchcore_promote_ratio=1.15`), and gating clean-reference overrides (`y_dis=0.70, pc_mult=1.15`) boosted `val` Hybrid class-aware F1 from `0.7789` -> `0.8648` and yielded **`0.9358`** on strict `test` with **`50/50` normal-board `PASS`**. Because Hybrid takes `421.47 ms` vs YOLO11n's `9.18 ms`, **YOLO11 remains the recommended default mode**, with Hybrid retained as an experimental high-precision/audit mode.
3. **PCBA Preservation:** Only 1 defect-free template and 1 annotated defective PCBA exist in the dataset; Phase 1 Classical PCBA inspection remains active and clean extension interfaces are preserved.
