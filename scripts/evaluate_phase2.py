"""CLI Runner for Full Phase 1 vs Phase 2 Quantitative Evaluation."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator_bare import BarePCBEvaluator
from app.evaluation.evaluator_pcba import PCBAEvaluator
from app.evaluation.phase2_evaluator import (
    evaluate_classical_bare_pcb,
    evaluate_hybrid_mode,
    evaluate_patchcore_model,
    evaluate_yolo_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 vs Phase 2 comparative evaluation.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/deeppcb_split_manifest.json"))
    parser.add_argument("--selected-yolo", type=Path, default=None, help="Override selected YOLO artifact dir.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/manifests/phase2_evaluation_results.json"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    # Determine selected YOLO dir
    sel_manifest = Path("artifacts/selected_models.json")
    if args.selected_yolo is not None:
        sel_yolo = args.selected_yolo
    elif sel_manifest.exists():
        sel_yolo = Path(json.loads(sel_manifest.read_text(encoding="utf-8"))["yolo_artifact_dir"])
    else:
        sel_yolo = Path("artifacts/yolo11n_bare_pcb")

    results = {}

    print("1. Running preserved Phase 1 evaluators (25 curated bare PCB + PCBA)...")
    p1_bare = BarePCBEvaluator().evaluate()
    p1_pcba = PCBAEvaluator().evaluate()
    results["phase1_preserved_curated_25"] = p1_bare.__dict__
    results["phase1_preserved_pcba"] = p1_pcba.__dict__

    print("2. Evaluating YOLO11n vs YOLO11s on val split (model selection)...")
    results["yolo11n_val"] = evaluate_yolo_model(Path("artifacts/yolo11n_bare_pcb"), manifest, split_name="val")
    results["yolo11s_val"] = evaluate_yolo_model(Path("artifacts/yolo11s_bare_pcb"), manifest, split_name="val")

    print(f"3. Evaluating selected YOLO ({sel_yolo}) on held-out test, unseen-groups, and curated_holdout...")
    results["yolo_selected_test"] = evaluate_yolo_model(sel_yolo, manifest, split_name="test")
    results["yolo_selected_test_unseen_groups"] = evaluate_yolo_model(sel_yolo, manifest, split_name="test", unseen_only=True)
    results["yolo_selected_curated_holdout"] = evaluate_yolo_model(sel_yolo, manifest, split_name="curated_holdout")

    print("4. Evaluating Classical CV on held-out test, unseen-groups, and curated_holdout...")
    results["classical_test"] = evaluate_classical_bare_pcb(manifest, split_name="test")
    results["classical_test_unseen_groups"] = evaluate_classical_bare_pcb(manifest, split_name="test", unseen_only=True)
    results["classical_curated_holdout"] = evaluate_classical_bare_pcb(manifest, split_name="curated_holdout")

    print("5. Evaluating PatchCore on val, test, unseen-groups, and curated_holdout...")
    pc_dir = Path("artifacts/patchcore_bare_pcb")
    results["patchcore_val"] = evaluate_patchcore_model(pc_dir, manifest, split_name="val")
    results["patchcore_test"] = evaluate_patchcore_model(pc_dir, manifest, split_name="test")
    results["patchcore_test_unseen_groups"] = evaluate_patchcore_model(pc_dir, manifest, split_name="test", unseen_only=True)
    results["patchcore_curated_holdout"] = evaluate_patchcore_model(pc_dir, manifest, split_name="curated_holdout")

    print("6. Evaluating Hybrid mode on test (500 pairs) and curated_holdout (25 pairs)...")
    results["hybrid_test"] = evaluate_hybrid_mode(manifest, split_name="test")
    results["hybrid_curated_holdout"] = evaluate_hybrid_mode(manifest, split_name="curated_holdout")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete evaluation results to {args.output}")


if __name__ == "__main__":
    main()
