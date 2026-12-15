"""CLI for Training and Benchmarking Normal-Only PatchCore on DeepPCB."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.training.patchcore_trainer import train_and_benchmark_patchcore


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PatchCore anomaly detector on normal-only DeepPCB templates.")
    parser.add_argument("--config", type=Path, default=Path("configs/patchcore_bare_pcb.yaml"))
    parser.add_argument("--ratios", type=float, nargs="+", default=None, help="Coreset ratios to benchmark.")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap normal training samples (smoke test).")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback.")
    args = parser.parse_args()

    meta = train_and_benchmark_patchcore(
        config_path=args.config,
        coreset_ratios=args.ratios,
        max_train_samples=args.max_samples,
        allow_cpu=args.allow_cpu,
    )
    summary_path = Path("artifacts/manifests/patchcore_training_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    print(f"\nPatchCore complete in {meta.training_duration_sec:.1f}s -> {summary_path}")
    print(json.dumps(meta.metrics["selected_coreset_benchmark"], indent=2))


if __name__ == "__main__":
    main()
