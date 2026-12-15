"""Stage 6 Model Selection Script: Benchmark YOLO11n vs YOLO11s on Val Split and Record Selected Artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.phase2_evaluator import evaluate_yolo_model
from app.models.metadata import validate_artifact_integrity


def select_best_yolo(
    manifest: dict,
    candidates: tuple[Path, ...] = (
        Path("artifacts/yolo11n_bare_pcb"),
        Path("artifacts/yolo11s_bare_pcb"),
    ),
) -> dict:
    """Compare YOLO11n and YOLO11s on the identical val split (never test) and select best."""
    evals = []
    for cdir in candidates:
        res = evaluate_yolo_model(cdir, manifest, split_name="val")
        evals.append({"artifact_dir": str(cdir.as_posix()), **res})

    # Selection criterion:
    # Primary: val mAP@0.5:0.95 & mAP@0.5; if within 0.015 mAP@0.5 of each other,
    # prefer lighter/faster model (lower latency & smaller size) for industrial deployment.
    evals_sorted = sorted(
        evals,
        key=lambda e: (
            e["ultralytics_map"].get("map50", 0.0),
            e["ultralytics_map"].get("map50_95", 0.0),
        ),
        reverse=True,
    )
    top = evals_sorted[0]
    chosen = top
    reason = f"Highest validation accuracy (mAP@0.5={top['ultralytics_map']['map50']}, mAP@0.5:0.95={top['ultralytics_map']['map50_95']})."

    if len(evals_sorted) > 1:
        other = evals_sorted[1]
        map_diff = top["ultralytics_map"]["map50"] - other["ultralytics_map"]["map50"]
        if map_diff <= 0.01 and other["latency"]["median_ms"] < top["latency"]["median_ms"]:
            chosen = other
            reason = (
                f"Validation mAP@0.5 is within {map_diff:.4f} of {top['model_name']} "
                f"({other['ultralytics_map']['map50']} vs {top['ultralytics_map']['map50']}), "
                f"while providing lower latency ({other['latency']['median_ms']}ms vs {top['latency']['median_ms']}ms) "
                f"and smaller footprint ({other['model_size_mb']}MB vs {top['model_size_mb']}MB)."
            )

    return {
        "selected_yolo_model": chosen["model_name"],
        "yolo_artifact_dir": chosen["artifact_dir"],
        "selection_reason": reason,
        "val_comparisons": evals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLO11n vs YOLO11s on validation split and write selected_models.json.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/deeppcb_split_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/selected_models.json"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selection = select_best_yolo(manifest)

    pc_dir = Path("artifacts/patchcore_bare_pcb")
    if (pc_dir / "metadata.json").exists():
        pc_meta = validate_artifact_integrity(pc_dir, verify_hash=True)
        selection["patchcore_model"] = pc_meta.model_name
        selection["patchcore_artifact_dir"] = str(pc_dir.as_posix())
        selection["patchcore_threshold"] = pc_meta.thresholds.get("image_threshold")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
