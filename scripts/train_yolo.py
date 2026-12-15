"""CLI for Training YOLO11n and YOLO11s Candidates on DeepPCB."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.training.yolo_trainer import train_yolo_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 bare PCB defect detection models.")
    parser.add_argument("--config", type=Path, default=Path("configs/yolo_bare_pcb.yaml"))
    parser.add_argument("--model", choices=["yolo11n", "yolo11s", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count (e.g. 2 for smoke test).")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if available.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback (not recommended for full runs).")
    parser.add_argument("--no-onnx", action="store_true", help="Skip ONNX export.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    candidates = cfg["model"]["candidates"]
    if args.model != "all":
        candidates = [c for c in candidates if c["name"] == args.model]

    results = {}
    for cand in candidates:
        name = cand["name"]
        print(f"\n=== Training {name} ({cand['pretrained_weights']}) ===")
        meta = train_yolo_candidate(
            model_name=name,
            pretrained_weights=cand["pretrained_weights"],
            artifact_dir=Path(cand["artifact_dir"]),
            config_path=args.config,
            epochs_override=args.epochs,
            batch_override=args.batch,
            resume=args.resume,
            allow_cpu=args.allow_cpu,
            export_onnx=not args.no_onnx,
        )
        results[name] = asdict(meta)
        print(f"Finished {name} in {meta.training_duration_sec:.1f}s | mAP50={meta.metrics['val_map50']} | mAP50-95={meta.metrics['val_map50_95']}")

    summary_path = Path("artifacts/manifests/yolo_training_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
