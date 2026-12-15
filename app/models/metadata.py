"""Standardized Model Artifact Metadata, Hashing, and Version Validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "2.0.0"


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ModelArtifactMetadata:
    """Provenance and configuration metadata required for every Phase 2 model artifact."""

    model_name: str
    architecture: str
    version: str = SCHEMA_VERSION
    training_dataset: str = "DeepPCB (tangsanli5201/DeepPCB)"
    dataset_split_hash: str = ""
    training_config: Dict[str, Any] = field(default_factory=dict)
    checkpoint_file: str = ""
    checkpoint_sha256: str = ""
    onnx_file: Optional[str] = None
    onnx_sha256: Optional[str] = None
    class_mapping: Dict[str, Any] = field(default_factory=dict)
    thresholds: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    hardware: Dict[str, Any] = field(default_factory=dict)
    training_duration_sec: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    license_info: Dict[str, str] = field(default_factory=dict)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "ModelArtifactMetadata":
        if not path.exists():
            raise FileNotFoundError(f"Model metadata not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        version = str(raw.get("version", ""))
        if not version.startswith("2."):
            raise ValueError(f"Incompatible artifact metadata version '{version}' in {path} (expected 2.x)")
        return cls(**raw)


def validate_artifact_integrity(
    artifact_dir: Path,
    checkpoint_override: Optional[Path] = None,
    verify_hash: bool = True,
) -> ModelArtifactMetadata:
    """Load metadata.json and verify checkpoint existence and SHA-256 integrity."""
    meta_path = artifact_dir / "metadata.json"
    meta = ModelArtifactMetadata.load(meta_path)

    ckpt_path = checkpoint_override or (artifact_dir / meta.checkpoint_file)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint missing: {ckpt_path}")

    if verify_hash and meta.checkpoint_sha256:
        actual = compute_sha256(ckpt_path)
        if actual != meta.checkpoint_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {ckpt_path}: expected {meta.checkpoint_sha256}, got {actual}"
            )
    return meta
