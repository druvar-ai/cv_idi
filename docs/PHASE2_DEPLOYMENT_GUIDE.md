# Phase 2 Local Deployment & Fresh-Clone Guide

This guide explains how to set up a clean GitHub clone, install dependencies, acquire/verify model artifacts, and launch the integrated Phase 2 AOI Streamlit application locally in WSL2.

---

## 1. Fresh-Clone Installation (WSL2 + CUDA)

```bash
git clone -b phase2-multi-model https://github.com/druvar-ai/cv_idi.git
cd cv_idi

# Create isolated Python 3.12 environment (does not disturb Windows Phase 1 env)
~/.pyenv/versions/3.12.11/bin/python -m venv ~/.venvs/cv_idi_p2
~/.venvs/cv_idi_p2/bin/pip install --upgrade pip wheel setuptools
~/.venvs/cv_idi_p2/bin/pip install -r requirements-phase2.txt
```

---

## 2. Model Artifact Acquisition, Metadata Validation & SHA-256 Verification

Large binary model weights (`.pt`, `.onnx`) are excluded from Git via `.gitignore`, while their `metadata.json` provenance manifests, schemas (`version: 2.0.0`), and SHA-256 digests are committed under `artifacts/`.

### Required Artifacts & Provenance
| Artifact | Required? | Version | Source / Provenance | Expected Disk Size | Committed Metadata |
|---|---|---|---|---|---|
| `artifacts/yolo11n_bare_pcb/best.pt` | **Yes** | `2.0.0` | Trained from Ultralytics `yolo11n.pt` (AGPL-3.0) on MIT DeepPCB | `5.25 MB` (+`10.14 MB` `.onnx`) | `artifacts/yolo11n_bare_pcb/metadata.json` |
| `artifacts/yolo11s_bare_pcb/best.pt` | Optional | `2.0.0` | Trained from Ultralytics `yolo11s.pt` (AGPL-3.0) on MIT DeepPCB | `18.29 MB` (+`36.14 MB` `.onnx`) | `artifacts/yolo11s_bare_pcb/metadata.json` |
| `artifacts/patchcore_bare_pcb/patchcore_bank.pt` | **Yes** | `2.0.0` | Fit on 773 normal DeepPCB templates via `wide_resnet50_2` | `18.12 MB` (+`263.12 MB` `backbone.pt`) | `artifacts/patchcore_bare_pcb/metadata.json` |

### Option A — Reproducibly Rebuild & Verify from Source (Fresh Clone)
```bash
# Downloads MIT DeepPCB, validates splits, trains YOLO11n/s & PatchCore, selects best, and verifies SHA-256:
~/.venvs/cv_idi_p2/bin/python scripts/setup_artifacts.py --rebuild-all
```

### Option B — Install Pre-Built Weights Directory & Verify SHA-256
```bash
~/.venvs/cv_idi_p2/bin/python scripts/setup_artifacts.py --from-dir /path/to/saved_artifacts --verify
```

### Option C — Verify Existing Local Artifacts
```bash
~/.venvs/cv_idi_p2/bin/python scripts/setup_artifacts.py --verify
```

**Missing/Corrupt Artifact Behavior:**
- `validate_artifact_integrity()` checks `metadata.json` schema (`2.x`), checkpoint file presence, and SHA-256 digest.
- If AI weights are missing on a fresh clone, the Streamlit Bare PCB page automatically opens the **Model Readiness** panel with exact error messages and remediation commands while keeping **Classical CV** and **PCBA Classical** fully operational.

---

## 3. Launching the Streamlit Application (WSL2 -> Windows Browser)

```bash
cd /mnt/d/coding/cv_idi
~/.venvs/cv_idi_p2/bin/streamlit run main.py --server.port 8501 --server.address 0.0.0.0
```
Open in Windows browser: `http://localhost:8501`

---

## 4. CPU Fallback & Automated Verification

- **CPU Fallback:** Passing `device="auto"` (default) automatically selects `cpu` when CUDA is unavailable.
- **Automated Tests & End-to-End Verification:**
  ```bash
  ~/.venvs/cv_idi_p2/bin/pytest -q
  ~/.venvs/cv_idi_p2/bin/python scripts/verify_workflow.py
  ~/.venvs/cv_idi_p2/bin/python scripts/verify_phase2.py
  ```
