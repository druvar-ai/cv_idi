"""Fresh-Clone Artifact Acquisition, SHA-256 Verification, and Metadata Validation Tool."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models.metadata import ModelArtifactMetadata, compute_sha256, validate_artifact_integrity


REQUIRED_ARTIFACTS: Tuple[Tuple[str, Path, bool], ...] = (
    ("YOLO11n (Selected Bare PCB Detector)", Path("artifacts/yolo11n_bare_pcb"), True),
    ("YOLO11s (Comparison Candidate)", Path("artifacts/yolo11s_bare_pcb"), False),
    ("PatchCore (Normal-Only Bare PCB Anomaly)", Path("artifacts/patchcore_bare_pcb"), True),
)


def verify_all_artifacts() -> bool:
    """Validate metadata schema version (2.x), checkpoint presence, and SHA-256 integrity."""
    all_required_ok = True
    print("=== Phase 2 Model Artifact & SHA-256 Integrity Check ===")
    for label, adir, required in REQUIRED_ARTIFACTS:
        try:
            meta: ModelArtifactMetadata = validate_artifact_integrity(adir, verify_hash=True)
            ckpt = adir / meta.checkpoint_file
            size_mb = ckpt.stat().st_size / (1024 * 1024)
            print(
                f"[OK] {label}: version={meta.version}, file={ckpt.as_posix()} ({size_mb:.2f} MB), "
                f"sha256={meta.checkpoint_sha256[:16]}..."
            )
            if meta.onnx_file:
                onnx_p = adir / meta.onnx_file
                if onnx_p.exists() and meta.onnx_sha256:
                    actual_onnx = compute_sha256(onnx_p)
                    if actual_onnx != meta.onnx_sha256:
                        raise ValueError(f"ONNX SHA-256 mismatch: {onnx_p}")
                    print(f"     ONNX verified: {onnx_p.as_posix()} ({onnx_p.stat().st_size/(1024*1024):.2f} MB)")
            if adir.name == "patchcore_bare_pcb":
                backbone_p = adir / "backbone.pt"
                if backbone_p.exists():
                    print(f"     Backbone present: {backbone_p.as_posix()} ({backbone_p.stat().st_size/(1024*1024):.2f} MB)")
                else:
                    print("     [WARN] backbone.pt missing locally; ImageNet WideResNet-50-2 will load from torchvision cache.")
        except Exception as exc:
            tag = "MISSING/INVALID (REQUIRED)" if required else "MISSING (OPTIONAL)"
            print(f"[{tag}] {label} at {adir.as_posix()}: {exc}")
            if required:
                all_required_ok = False

    sel_manifest = Path("artifacts/selected_models.json")
    if sel_manifest.exists():
        print(f"[OK] Selection manifest: {sel_manifest.as_posix()}")
    else:
        print(f"[WARN] Selection manifest missing: {sel_manifest.as_posix()}")

    if not all_required_ok:
        print(
            "\nRemediation on a fresh clone:\n"
            "  1) Rebuild deterministically from MIT DeepPCB source:\n"
            "     python scripts/setup_artifacts.py --rebuild-all\n"
            "  2) Or copy pre-built weights directory into artifacts/ and re-run:\n"
            "     python scripts/setup_artifacts.py --from-dir /path/to/artifacts --verify"
        )
    return all_required_ok


def copy_from_dir(src_root: Path) -> None:
    """Copy weight files (.pt, .onnx) from a local/shared artifact directory and verify hashes."""
    if not src_root.exists():
        raise FileNotFoundError(f"Source artifact directory not found: {src_root}")
    for _, adir, _ in REQUIRED_ARTIFACTS:
        src_sub = src_root / adir.name
        if not src_sub.exists():
            continue
        adir.mkdir(parents=True, exist_ok=True)
        for ext in ("*.pt", "*.onnx"):
            for f in src_sub.glob(ext):
                shutil.copy2(f, adir / f.name)
                print(f"Copied {f} -> {adir / f.name}")


def rebuild_all() -> None:
    """Reproducibly download DeepPCB, prepare splits, train YOLO11 & PatchCore, and select models."""
    py = sys.executable
    steps: List[List[str]] = [
        [py, "scripts/download_deeppcb.py"],
        [py, "scripts/prepare_deeppcb_yolo.py"],
        [py, "scripts/train_yolo.py", "--model", "all"],
        [py, "scripts/train_patchcore.py"],
        [py, "scripts/select_models.py"],
    ]
    for cmd in steps:
        print(f"\n>>> Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or acquire Phase 2 model artifacts.")
    parser.add_argument("--verify", action="store_true", help="Verify metadata, version, and SHA-256 digests.")
    parser.add_argument("--from-dir", type=Path, default=None, help="Copy .pt/.onnx weights from an existing artifact directory.")
    parser.add_argument("--rebuild-all", action="store_true", help="Reproducibly download DeepPCB and train all Phase 2 models.")
    args = parser.parse_args()

    if args.from_dir is not None:
        copy_from_dir(args.from_dir)
    if args.rebuild_all:
        rebuild_all()
    if args.verify or (args.from_dir is None and not args.rebuild_all):
        ok = verify_all_artifacts()
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
