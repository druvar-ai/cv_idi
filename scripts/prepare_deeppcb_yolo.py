"""Reproducible CLI to validate DeepPCB boxes, build splits, and generate YOLO data.yaml."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.training.dataset_prep import prepare_deeppcb_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepPCB dataset splits for YOLO11 and PatchCore.")
    parser.add_argument("--deeppcb-root", type=Path, default=Path("datasets/deeppcb_full"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/yolo_bare_pcb"))
    parser.add_argument("--curated-dir", type=Path, default=Path("datasets/bare_pcb"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/deeppcb_split_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_deeppcb_splits(
        deeppcb_root=args.deeppcb_root,
        output_dir=args.output_dir,
        curated_dir=args.curated_dir,
        manifest_path=args.manifest,
        seed=args.seed,
    )
    print(f"Split preparation complete. split_hash={manifest['split_hash']}")
    print(f"Rejected boxes: {manifest['rejected_boxes']}")
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
