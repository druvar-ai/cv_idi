"""Unit Tests for Phase 2 Dataset Preparation, Bounding-Box Validation, and PatchCore Mechanics."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from app.models.metadata import ModelArtifactMetadata, validate_artifact_integrity
from app.models.patchcore_detector import (
    PatchCoreFeatureExtractor,
    greedy_coreset_subsample,
    preprocess_bgr_for_patchcore,
    render_anomaly_heatmap,
)
from app.models.pcba_extensions import get_pcba_extension_feasibility
from app.training.dataset_prep import (
    DEEPPCB_TO_YOLO_CLASS,
    YOLO_CLASS_NAMES,
    parse_deeppcb_annotation,
    validate_and_convert_box,
)
from app.training.patchcore_trainer import _verify_normal_only_paths, calibrate_threshold_youden_f1


def test_deeppcb_to_yolo_class_mapping():
    assert DEEPPCB_TO_YOLO_CLASS[1] == (0, "open")
    assert DEEPPCB_TO_YOLO_CLASS[2] == (1, "short")
    assert DEEPPCB_TO_YOLO_CLASS[3] == (2, "mouse_bite")
    assert DEEPPCB_TO_YOLO_CLASS[4] == (3, "spur")
    assert DEEPPCB_TO_YOLO_CLASS[6] == (4, "pin_hole")
    assert DEEPPCB_TO_YOLO_CLASS[5] == (5, "spurious_copper")
    assert len(YOLO_CLASS_NAMES) == 6


def test_bounding_box_validation_rejects_invalid():
    # Valid box
    valid = validate_and_convert_box(100, 200, 140, 260, raw_class_id=6, img_width=640, img_height=640)
    assert valid is not None
    assert valid.yolo_class_id == 4
    assert valid.class_name == "pin_hole"
    assert 0.0 < valid.cx_norm < 1.0

    # Zero area & inverted boxes rejected
    assert validate_and_convert_box(100, 100, 100, 150, 1) is None
    assert validate_and_convert_box(120, 100, 100, 150, 1) is None
    # Out-of-bounds rejected
    assert validate_and_convert_box(-1, 10, 50, 50, 1) is None
    assert validate_and_convert_box(10, 10, 641, 50, 1) is None
    # Invalid class ID (0 or 99) rejected
    assert validate_and_convert_box(10, 10, 50, 50, 0) is None
    assert validate_and_convert_box(10, 10, 50, 50, 99) is None


def test_parse_deeppcb_annotation_filters_bad_lines(tmp_path):
    ann = tmp_path / "sample.txt"
    ann.write_text(
        "10 20 50 60 1\n"
        "10 10 10 20 2\n"   # zero width
        "bad line\n"
        "5 5 25 25 5\n",
        encoding="utf-8",
    )
    boxes, rejected = parse_deeppcb_annotation(ann)
    assert len(boxes) == 2
    assert rejected == 2
    assert boxes[0].class_name == "open"
    assert boxes[1].class_name == "spurious_copper"


def test_split_manifest_integrity_if_present():
    manifest_p = Path("artifacts/manifests/deeppcb_split_manifest.json")
    if not manifest_p.exists():
        pytest.skip("Split manifest not generated in workspace")
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    splits = m["splits"]
    train_ids = {r["sample_id"] for r in splits["train"]}
    val_ids = {r["sample_id"] for r in splits["val"]}
    cur_ids = {r["sample_id"] for r in splits["curated_holdout"]}
    test_ids = {r["sample_id"] for r in splits["test"]}
    assert not (train_ids & val_ids)
    assert not (train_ids & cur_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    # Strict board-group disjointness among train, val, and test
    train_grps = {r["group"] for r in splits["train"]}
    val_grps = {r["group"] for r in splits["val"]}
    test_grps = {r["group"] for r in splits["test"]}
    cur_grps = {r["group"] for r in splits["curated_holdout"]}
    assert not (train_grps & val_grps)
    assert not (train_grps & test_grps)
    assert not (val_grps & test_grps)
    assert not (cur_grps & test_grps)
    assert m["rejected_boxes"] == 0


def test_patchcore_feature_extractor_and_coreset_deterministic():
    ext = PatchCoreFeatureExtractor(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        neighborhood_kernel_size=3,
        target_embed_dim=256,
        l2_normalize=True,
        pretrained=False,
    )
    img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    t = preprocess_bgr_for_patchcore(img, input_size=(128, 128))
    feats, grid = ext(t)
    assert feats.shape == (grid[0] * grid[1], 256)
    norms = torch.norm(feats, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    # Greedy coreset determinism and target size
    bank_a, idx_a = greedy_coreset_subsample(feats, coreset_ratio=0.25, projection_dim=64, seed=42)
    bank_b, idx_b = greedy_coreset_subsample(feats, coreset_ratio=0.25, projection_dim=64, seed=42)
    assert bank_a.shape[0] == int(round(feats.shape[0] * 0.25))
    assert torch.equal(idx_a, idx_b)
    assert torch.allclose(bank_a, bank_b)


def test_patchcore_heatmap_and_normal_only_guard():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    amap = np.random.rand(64, 64).astype(np.float32)
    vis = render_anomaly_heatmap(img, amap)
    assert vis.shape == (64, 64, 3)
    assert vis.dtype == np.uint8

    with pytest.raises(ValueError, match="Normal-only validation failed"):
        _verify_normal_only_paths([Path("00041000_test.jpg")])
    _verify_normal_only_paths([Path("00041000_temp.jpg")])


def test_threshold_calibration_youden_f1():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_scores = [0.1, 0.2, 0.25, 0.3, 0.7, 0.8, 0.85, 0.9]
    res = calibrate_threshold_youden_f1(y_true, y_scores)
    assert res["val_image_auroc"] == 1.0
    assert res["val_f1"] == 1.0
    assert 0.3 < res["threshold"] <= 0.7


def test_missing_artifact_and_version_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_artifact_integrity(tmp_path / "nonexistent")

    bad_dir = tmp_path / "bad_ver"
    bad_dir.mkdir()
    (bad_dir / "metadata.json").write_text(json.dumps({"model_name": "x", "architecture": "y", "version": "1.0.0"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible artifact metadata version"):
        validate_artifact_integrity(bad_dir)

    miss_ckpt = tmp_path / "miss_ckpt"
    miss_ckpt.mkdir()
    ModelArtifactMetadata(model_name="m", architecture="a", checkpoint_file="missing.pt").save(miss_ckpt / "metadata.json")
    with pytest.raises(FileNotFoundError, match="checkpoint missing"):
        validate_artifact_integrity(miss_ckpt)


def test_pcba_extension_feasibility_reports_honest_status():
    statuses = get_pcba_extension_feasibility(Path("datasets/assembled_pcb"))
    assert len(statuses) == 2
    assert all(not s.implemented for s in statuses)
    assert all(not s.feasible_with_current_data for s in statuses)
