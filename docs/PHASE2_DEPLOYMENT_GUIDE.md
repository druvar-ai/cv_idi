# Phase 2 Local Deployment & Execution Guide

This guide explains how to deploy and run the integrated Phase 2 AOI Streamlit application locally in WSL2 (with GPU acceleration) and access it from a Windows browser—fully offline once dependencies and artifacts are installed.

---

## 1. Model Artifacts & Disk Requirements

Trained model artifacts live under `artifacts/`:
- `artifacts/yolo11n_bare_pcb/`: `best.pt` (~5.3 MB), `best.onnx` (~10.1 MB), `metadata.json`
- `artifacts/yolo11s_bare_pcb/`: `best.pt` (~18.3 MB), `best.onnx` (~36.1 MB), `metadata.json`
- `artifacts/patchcore_bare_pcb/`: `patchcore_bank.pt` (~18.1 MB), `backbone.pt` (~263 MB), `metadata.json`
- `artifacts/selected_models.json`: active model selection manifest

If `artifacts/` weights are not present locally (e.g., fresh clone), regenerate them by running the commands in `docs/PHASE2_TRAINING_GUIDE.md`.

---

## 2. Launching the Streamlit Application (WSL2 -> Windows Browser)

```bash
cd /mnt/d/coding/cv_idi
~/.venvs/cv_idi_p2/bin/streamlit run main.py --server.port 8501 --server.address 0.0.0.0
```

Then open in your Windows browser:
- `http://localhost:8501`

---

## 3. CPU Fallback Mode

If CUDA is unavailable (e.g., running on a machine without an NVIDIA GPU), `YOLO11DefectDetector` and `PatchCoreAnomalyDetector` automatically fall back to `cpu` when `device="auto"` is used. Missing or SHA-256-mismatched artifacts are detected by `validate_artifact_integrity()` and surfaced cleanly in the Model Readiness panel without crashing the app, keeping `Classical CV` operational.

---

## 4. Automated Verification & End-to-End Smoke Run

```bash
# Run unit + checkpoint integration tests
~/.venvs/cv_idi_p2/bin/pytest -q

# Run end-to-end Phase 1 workflow verification (preserved)
~/.venvs/cv_idi_p2/bin/python scripts/verify_workflow.py

# Run end-to-end Phase 2 verification (Classical CV, YOLO11, PatchCore, Hybrid + PCBA)
~/.venvs/cv_idi_p2/bin/python scripts/verify_phase2.py
```
