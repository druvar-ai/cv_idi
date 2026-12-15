"""Dataset Preparation, Bounding-Box Validation, and Split Manifest Generation for DeepPCB."""

from __future__ import annotations

import collections
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Sequence, Tuple
import yaml


# Explicit DeepPCB raw class ID (1..6) -> YOLO canonical class ID (0..5) and name
DEEPPCB_TO_YOLO_CLASS: Dict[int, Tuple[int, str]] = {
    1: (0, "open"),
    2: (1, "short"),
    3: (2, "mouse_bite"),
    4: (3, "spur"),
    6: (4, "pin_hole"),
    5: (5, "spurious_copper"),
}

YOLO_CLASS_NAMES: List[str] = [
    "open",
    "short",
    "mouse_bite",
    "spur",
    "pin_hole",
    "spurious_copper",
]

# Phase 1 Classical CV names for cross-pipeline comparison
YOLO_TO_PHASE1_NAME: Dict[str, str] = {
    "open": "open",
    "short": "short",
    "mouse_bite": "mousebite",
    "spur": "spur",
    "pin_hole": "pin-hole",
    "spurious_copper": "copper",
}

DEFAULT_VAL_GROUPS = ("group44000", "group50600", "group77000")
DEFAULT_UNSEEN_TEST_GROUPS = ("group12000", "group12100", "group12300", "group90100")


@dataclass(frozen=True)
class ValidatedBox:
    """A validated bounding box in pixel XYXY and normalized YOLO XYWH formats."""

    raw_class_id: int
    yolo_class_id: int
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int
    cx_norm: float
    cy_norm: float
    w_norm: float
    h_norm: float

    def to_yolo_line(self) -> str:
        return (
            f"{self.yolo_class_id} "
            f"{self.cx_norm:.6f} {self.cy_norm:.6f} "
            f"{self.w_norm:.6f} {self.h_norm:.6f}"
        )


def validate_and_convert_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    raw_class_id: int,
    img_width: int = 640,
    img_height: int = 640,
) -> Optional[ValidatedBox]:
    """Validate one DeepPCB box and convert it to normalized YOLO coordinates.

    Returns None when the box has non-positive area, lies outside image bounds,
    or uses an unknown DeepPCB class ID.
    """
    if raw_class_id not in DEEPPCB_TO_YOLO_CLASS:
        return None
    if img_width <= 0 or img_height <= 0:
        return None
    if x1 < 0 or y1 < 0 or x2 > img_width or y2 > img_height:
        return None
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return None

    yolo_id, cname = DEEPPCB_TO_YOLO_CLASS[raw_class_id]
    cx = (x1 + x2) / (2.0 * img_width)
    cy = (y1 + y2) / (2.0 * img_height)
    wn = bw / float(img_width)
    hn = bh / float(img_height)

    return ValidatedBox(
        raw_class_id=raw_class_id,
        yolo_class_id=yolo_id,
        class_name=cname,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        cx_norm=cx,
        cy_norm=cy,
        w_norm=wn,
        h_norm=hn,
    )


def parse_deeppcb_annotation(
    ann_path: Path,
    img_width: int = 640,
    img_height: int = 640,
) -> Tuple[List[ValidatedBox], int]:
    """Parse and validate all boxes in a DeepPCB annotation .txt file.

    Returns (valid_boxes, rejected_count).
    """
    valid: List[ValidatedBox] = []
    rejected = 0
    text = ann_path.read_text(encoding="utf-8")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            rejected += 1
            continue
        try:
            x1, y1, x2, y2, raw_cls = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        except ValueError:
            rejected += 1
            continue

        box = validate_and_convert_box(x1, y1, x2, y2, raw_cls, img_width=img_width, img_height=img_height)
        if box is None:
            rejected += 1
        else:
            valid.append(box)
    return valid, rejected


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_curated_holdout_ids(curated_dir: Path) -> set[str]:
    ann_dir = curated_dir / "annotations"
    if not ann_dir.exists():
        return set()
    return {p.stem for p in ann_dir.glob("*.txt")}


def _parse_split_index(pcb_data_dir: Path, filename: str) -> List[Tuple[str, str, Path, Path, Path]]:
    """Return list of (sample_id, group_name, temp_path, test_path, ann_path)."""
    index_path = pcb_data_dir / filename
    entries = []
    for raw in index_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        img_rel, ann_rel = line.split()
        group_name = img_rel.split("/")[0]
        stem = Path(img_rel).stem
        parent = (pcb_data_dir / img_rel).parent
        temp_path = parent / f"{stem}_temp.jpg"
        test_path = parent / f"{stem}_test.jpg"
        ann_path = pcb_data_dir / ann_rel
        if not (temp_path.exists() and test_path.exists() and ann_path.exists()):
            raise FileNotFoundError(f"Missing DeepPCB pair files for {stem}: {temp_path}, {test_path}, {ann_path}")
        entries.append((stem, group_name, temp_path, test_path, ann_path))
    return entries


def prepare_deeppcb_splits(
    deeppcb_root: Path = Path("datasets/deeppcb_full"),
    output_dir: Path = Path("datasets/yolo_bare_pcb"),
    curated_dir: Path = Path("datasets/bare_pcb"),
    manifest_path: Path = Path("artifacts/manifests/deeppcb_split_manifest.json"),
    val_groups: Sequence[str] = DEFAULT_VAL_GROUPS,
    seed: int = 42,
    img_width: int = 640,
    img_height: int = 640,
    clean: bool = True,
) -> Dict:
    """Build deterministic, group-disjoint YOLO and PatchCore splits from DeepPCB."""
    pcb_data_dir = deeppcb_root / "PCBData"
    if not (pcb_data_dir / "trainval.txt").exists():
        raise FileNotFoundError(f"DeepPCB trainval.txt not found at {pcb_data_dir}")

    curated_ids = _load_curated_holdout_ids(curated_dir)
    val_group_set = set(val_groups)
    unseen_test_set = set(DEFAULT_UNSEEN_TEST_GROUPS)

    trainval_entries = _parse_split_index(pcb_data_dir, "trainval.txt")
    test_entries = _parse_split_index(pcb_data_dir, "test.txt")

    splits: Dict[str, List[Tuple[str, str, Path, Path, Path]]] = {
        "train": [],
        "val": [],
        "curated_holdout": [],
        "test": [],
        "test_overlapping_groups": [],
    }

    for entry in trainval_entries:
        stem, grp, _, _, _ = entry
        if stem in curated_ids:
            splits["curated_holdout"].append(entry)
        elif grp in val_group_set:
            splits["val"].append(entry)
        else:
            splits["train"].append(entry)

    # Strictly enforce group-disjoint test split: only unseen board groups belong in `test`;
    # official test.txt entries sharing master-board groups with train/val are quarantined.
    for entry in test_entries:
        _, grp, _, _, _ = entry
        if grp in unseen_test_set:
            splits["test"].append(entry)
        else:
            splits["test_overlapping_groups"].append(entry)

    # Sort deterministically by sample_id
    for k in splits:
        splits[k].sort(key=lambda e: e[0])

    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_records: Dict[str, List[Dict]] = {}
    split_stats: Dict[str, Dict] = {}
    rejected_total = 0

    for split_name, items in splits.items():
        img_out_dir = output_dir / split_name / "images"
        lbl_out_dir = output_dir / split_name / "labels"
        tmpl_out_dir = output_dir / split_name / "templates"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        tmpl_out_dir.mkdir(parents=True, exist_ok=True)

        class_counts = collections.Counter()
        group_counts = collections.Counter()
        seen_temp_hashes: set[str] = set()
        records: List[Dict] = []

        for stem, grp, temp_p, test_p, ann_p in items:
            boxes, rejected = parse_deeppcb_annotation(ann_p, img_width=img_width, img_height=img_height)
            rejected_total += rejected
            if not boxes:
                raise ValueError(f"Sample {stem} in {split_name} has zero valid bounding boxes after validation.")

            # Copy test image, template image, and write YOLO label
            dst_test = img_out_dir / f"{stem}_test.jpg"
            dst_temp = tmpl_out_dir / f"{stem}_temp.jpg"
            dst_lbl = lbl_out_dir / f"{stem}_test.txt"

            shutil.copy2(test_p, dst_test)
            shutil.copy2(temp_p, dst_temp)
            dst_lbl.write_text("\n".join(b.to_yolo_line() for b in boxes) + "\n", encoding="utf-8")

            temp_hash = sha256_file(temp_p)
            test_hash = sha256_file(test_p)
            is_unique_temp = temp_hash not in seen_temp_hashes
            seen_temp_hashes.add(temp_hash)

            for b in boxes:
                class_counts[b.class_name] += 1
            group_counts[grp] += 1

            records.append(
                {
                    "sample_id": stem,
                    "group": grp,
                    "is_unseen_group": (grp in unseen_test_set) if split_name == "test" else (split_name != "train"),
                    "test_image": str(dst_test.as_posix()),
                    "template_image": str(dst_temp.as_posix()),
                    "yolo_label": str(dst_lbl.as_posix()),
                    "source_annotation": str(ann_p.as_posix()),
                    "test_sha256": test_hash,
                    "template_sha256": temp_hash,
                    "is_unique_template_in_split": is_unique_temp,
                    "num_boxes": len(boxes),
                }
            )

        split_records[split_name] = records
        split_stats[split_name] = {
            "num_pairs": len(records),
            "unique_templates": len(seen_temp_hashes),
            "total_boxes": sum(class_counts.values()),
            "class_distribution": {cname: class_counts.get(cname, 0) for cname in YOLO_CLASS_NAMES},
            "groups": dict(sorted(group_counts.items())),
        }

    # Verify zero sample-ID or image-hash leakage across all splits
    id_sets = {k: {r["sample_id"] for r in recs} for k, recs in split_records.items()}
    group_sets = {k: {r["group"] for r in recs} for k, recs in split_records.items()}
    hash_sets = {
        k: {r["test_sha256"] for r in recs} | {r["template_sha256"] for r in recs}
        for k, recs in split_records.items()
    }
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            if id_sets[a] & id_sets[b]:
                raise RuntimeError(f"Sample ID leakage detected between {a} and {b}!")
            if hash_sets[a] & hash_sets[b]:
                raise RuntimeError(f"Image hash leakage detected between {a} and {b}!")

    # Strictly assert board-group disjointness among core splits (train, val, test) and curated_holdout vs test
    for a, b in (("train", "val"), ("train", "test"), ("val", "test"), ("curated_holdout", "test")):
        overlap = group_sets[a] & group_sets[b]
        if overlap:
            raise RuntimeError(f"Board-group leakage detected between {a} and {b}: {sorted(overlap)}")

    # Write Ultralytics data.yaml
    data_yaml = {
        "path": str(output_dir.resolve().as_posix()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(YOLO_CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(YOLO_CLASS_NAMES)},
    }
    data_yaml_path = output_dir / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Compute deterministic split hash
    manifest_payload = {
        "dataset_name": "DeepPCB",
        "source_url": "https://github.com/tangsanli5201/DeepPCB",
        "license": "MIT",
        "seed": seed,
        "image_size": [img_width, img_height],
        "class_mapping": {
            "raw_to_yolo": {str(k): {"yolo_id": v[0], "name": v[1]} for k, v in DEEPPCB_TO_YOLO_CLASS.items()},
            "yolo_names": YOLO_CLASS_NAMES,
        },
        "rejected_boxes": rejected_total,
        "val_groups": sorted(val_group_set),
        "unseen_test_groups": sorted(unseen_test_set),
        "summary": split_stats,
        "splits": split_records,
    }
    split_hash = hashlib.sha256(
        json.dumps(
            {k: [r["sample_id"] for r in v] for k, v in split_records.items()},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    manifest_payload["split_hash"] = split_hash

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return manifest_payload
