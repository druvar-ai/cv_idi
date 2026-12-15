# Phase 2 Reproducible Training Guide (WSL2 + RTX 4060)

All ML/DL training runs in a dedicated WSL2 Ubuntu Python `3.12.11` virtual environment (`~/.venvs/cv_idi_p2`) with CUDA-enabled PyTorch so the Phase 1 Windows environment remains undisturbed.

---

## 1. Environment Setup (WSL2)

```bash
cd /mnt/d/coding/cv_idi

# Verify NVIDIA GPU visibility inside WSL
nvidia-smi

# Create isolated Python 3.12 virtual environment (if not already present)
mkdir -p ~/.venvs
~/.pyenv/versions/3.12.11/bin/python -m venv ~/.venvs/cv_idi_p2
~/.venvs/cv_idi_p2/bin/pip install --upgrade pip wheel setuptools
~/.venvs/cv_idi_p2/bin/pip install -r requirements-phase2.txt

# Verify CUDA availability in PyTorch
~/.venvs/cv_idi_p2/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. Dataset Download & Split Preparation

```bash
# 1. Clone DeepPCB (1,500 pairs, MIT License) into gitignored datasets/deeppcb_full/
~/.venvs/cv_idi_p2/bin/python scripts/download_deeppcb.py

# 2. Validate boxes, map raw classes (1..6) -> YOLO (0..5), and build group-disjoint splits
~/.venvs/cv_idi_p2/bin/python scripts/prepare_deeppcb_yolo.py
```

Outputs:
- `datasets/yolo_bare_pcb/data.yaml`
- `artifacts/manifests/deeppcb_split_manifest.json` (contains deterministic `split_hash`, SHA-256 digests, and per-split class distributions)

---

## 3. YOLO11 Training (`YOLO11n` and `YOLO11s`)

Configuration: `configs/yolo_bare_pcb.yaml` (`imgsz=640`, `batch=16`, `epochs=50`, `patience=12`, `AdamW`, `lr0=0.0015`, `seed=42`).

```bash
# Optional 2-epoch smoke test first to verify VRAM & throughput
~/.venvs/cv_idi_p2/bin/python scripts/train_yolo.py --model yolo11n --epochs 2 --no-onnx

# Full training of both candidates (resumable via --resume)
~/.venvs/cv_idi_p2/bin/python scripts/train_yolo.py --model all
```

Artifacts produced:
- `artifacts/yolo11n_bare_pcb/{best.pt, best.onnx, results.csv, metadata.json}`
- `artifacts/yolo11s_bare_pcb/{best.pt, best.onnx, results.csv, metadata.json}`
- `artifacts/manifests/yolo_training_summary.json`

---

## 4. PatchCore Normal-Only Training & Coreset Calibration

Configuration: `configs/patchcore_bare_pcb.yaml` (`wide_resnet50_2`, `layers=["layer2", "layer1"]`, `input_size=[320, 320]`, `target_embed_dim=768`).

```bash
# Optional 30-image smoke test
~/.venvs/cv_idi_p2/bin/python scripts/train_patchcore.py --max-samples 30 --ratios 0.10

# Full 773-template normal-only training + coreset ratio benchmarking on val split
~/.venvs/cv_idi_p2/bin/python -u scripts/train_patchcore.py --ratios 0.025 0.015 0.010
```

Artifacts produced:
- `artifacts/patchcore_bare_pcb/{patchcore_bank.pt, backbone.pt, metadata.json}`
- `artifacts/manifests/patchcore_training_summary.json`

---

## 5. Validation-Only Model Selection & Full Comparative Evaluation

```bash
# Select best YOLO model on val split and lock artifacts/selected_models.json
~/.venvs/cv_idi_p2/bin/python scripts/select_models.py

# Run complete held-out evaluation (Classical CV vs YOLO11 vs PatchCore vs Hybrid)
~/.venvs/cv_idi_p2/bin/python scripts/evaluate_phase2.py
```
