"""YOLO11 Bare PCB Defect Detector Wrapper (Inference, Visualization & Validation)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.models.metadata import ModelArtifactMetadata, validate_artifact_integrity
from app.training.dataset_prep import YOLO_CLASS_NAMES


YOLO_COLORS: Dict[str, Tuple[int, int, int]] = {
    "open": (0, 0, 255),             # Red
    "short": (0, 165, 255),          # Orange
    "mouse_bite": (255, 0, 255),     # Magenta
    "spur": (255, 255, 0),           # Cyan
    "pin_hole": (255, 80, 0),        # Blue
    "spurious_copper": (0, 220, 220) # Yellow
}


@dataclass
class YOLODetection:
    """Single YOLO11 defect detection."""

    detection_id: int
    class_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    centroid: Tuple[float, float]
    area: float
    confidence: float
    source_model: str = "YOLO11"


@dataclass
class YOLOInferenceResult:
    """Structured inference result from YOLO11 bare PCB detector."""

    model_name: str
    device: str
    detections: List[YOLODetection] = field(default_factory=list)
    counts_by_class: Dict[str, int] = field(default_factory=dict)
    inference_time_ms: float = 0.0
    annotated_image: Optional[np.ndarray] = None
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45


def draw_yolo_detections(
    image_bgr: np.ndarray,
    detections: List[YOLODetection],
) -> np.ndarray:
    """Render bounding boxes and class/confidence labels on a copy of image_bgr."""
    vis = image_bgr.copy()
    for det in detections:
        col = YOLO_COLORS.get(det.class_name, (0, 255, 0))
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        label = f"{det.class_name} ({det.confidence:.2f})"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        y_top = max(0, y1 - lh - 6)
        cv2.rectangle(vis, (x1, y_top), (x1 + lw + 4, y1), col, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 2, max(lh + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


class YOLO11DefectDetector:
    """Thread-safe inference wrapper around trained Ultralytics YOLO11 bare PCB models."""

    def __init__(
        self,
        artifact_dir: Path,
        device: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        verify_hash: bool = True,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.metadata: ModelArtifactMetadata = validate_artifact_integrity(
            self.artifact_dir, verify_hash=verify_hash
        )
        self.ckpt_path = self.artifact_dir / self.metadata.checkpoint_file
        self.imgsz = int(imgsz)
        self.iou_threshold = float(iou_threshold)

        default_conf = float(self.metadata.thresholds.get("conf_threshold", 0.25))
        self.conf_threshold = float(conf_threshold if conf_threshold is not None else default_conf)

        import torch
        if device is None or device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = "cpu"
            else:
                self.device = device

        from ultralytics import YOLO
        self._model = YOLO(str(self.ckpt_path))

        # Class names mapping from metadata or canonical defaults
        raw_names = self.metadata.class_mapping.get("yolo_names")
        if isinstance(raw_names, list) and len(raw_names) == 6:
            self.class_names = list(raw_names)
        else:
            self.class_names = list(YOLO_CLASS_NAMES)

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        render_vis: bool = True,
    ) -> YOLOInferenceResult:
        """Run YOLO11 inference on a BGR image and return standardized detections."""
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.ndim < 2:
            raise ValueError("Invalid input image provided to YOLO11DefectDetector.")
        if image_bgr.size == 0:
            raise ValueError("Empty input image provided to YOLO11DefectDetector.")

        conf = float(conf_threshold if conf_threshold is not None else self.conf_threshold)
        iou = float(iou_threshold if iou_threshold is not None else self.iou_threshold)

        img_h, img_w = image_bgr.shape[:2]
        if image_bgr.ndim == 2:
            img_in = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        elif image_bgr.shape[2] == 4:
            img_in = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
        else:
            img_in = image_bgr

        t0 = time.perf_counter()
        results = self._model.predict(
            source=img_in,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[YOLODetection] = []
        counts: Dict[str, int] = {name: 0 for name in self.class_names}

        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.detach().cpu().numpy()
                cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
                conf_arr = boxes.conf.detach().cpu().numpy()

                for idx, (box, cid, cscore) in enumerate(zip(xyxy_arr, cls_arr, conf_arr), start=1):
                    x1 = max(0, min(img_w - 1, int(round(float(box[0])))))
                    y1 = max(0, min(img_h - 1, int(round(float(box[1])))))
                    x2 = max(0, min(img_w, int(round(float(box[2])))))
                    y2 = max(0, min(img_h, int(round(float(box[3])))))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cname = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"class_{cid}"
                    area = float((x2 - x1) * (y2 - y1))
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    counts[cname] = counts.get(cname, 0) + 1
                    detections.append(
                        YOLODetection(
                            detection_id=idx,
                            class_id=int(cid),
                            class_name=cname,
                            bbox=(x1, y1, x2, y2),
                            centroid=(cx, cy),
                            area=area,
                            confidence=float(cscore),
                            source_model=self.metadata.model_name,
                        )
                    )

        vis = draw_yolo_detections(img_in, detections) if render_vis else None
        return YOLOInferenceResult(
            model_name=self.metadata.model_name,
            device=self.device,
            detections=detections,
            counts_by_class=counts,
            inference_time_ms=round(elapsed_ms, 2),
            annotated_image=vis,
            conf_threshold=conf,
            iou_threshold=iou,
        )
