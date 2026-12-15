"""Clean Extension Interfaces and Feasibility Audit for Future PCBA Deep Learning Models.

Based on the Phase 2 dataset audit (docs/PHASE2_DATASET_AUDIT.md), the available
Enics/NanoNets PCBA dataset contains only 1 independent defect-free reference board
(template_pcba_01.jpg, 60 components) and 1 annotated defective test board
(test_pcba_01_defective.jpg, 59 components), plus 5 unannotated perturbation images.
Neither a generalizable PCBA PatchCore memory bank nor a Siamese component-pair
network can be validly trained without fabricating labels or leaking single-board data.
These interfaces preserve clean extensibility for future multi-board PCBA datasets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class PCBAExtensionFeasibility:
    """Audited readiness status for conditional PCBA deep learning extensions."""

    extension_name: str
    implemented: bool
    feasible_with_current_data: bool
    available_normal_boards: int
    available_annotated_pairs: int
    reason: str


@dataclass
class ComponentPairComparison:
    """Result contract for a future Siamese component ROI comparator."""

    component_name: str
    is_present_in_test: bool
    spatial_iou_with_nominal: float
    embedding_distance: Optional[float]
    similarity_threshold: Optional[float]
    predicted_match: Optional[bool]
    note: str = ""


class BasePCBAAnomalyDetector(ABC):
    """Abstract interface for a future multi-board PCBA PatchCore anomaly detector."""

    @abstractmethod
    def fit_normal_boards(self, normal_board_images: List[np.ndarray]) -> Dict[str, Any]:
        """Fit normal-only memory bank on multiple independent defect-free PCBA boards."""

    @abstractmethod
    def predict_board(self, test_bgr: np.ndarray) -> Dict[str, Any]:
        """Return board-level anomaly score and localized heatmap."""


class BaseComponentComparator(ABC):
    """Abstract interface for a future Siamese reference/test SMT component comparator.

    Implementations MUST pair embedding distance with explicit component presence
    and spatial correspondence verification, since Siamese similarity alone cannot
    reliably detect missing components.
    """

    @abstractmethod
    def compare_component_pair(
        self,
        ref_roi_bgr: np.ndarray,
        test_roi_bgr: Optional[np.ndarray],
        nominal_bbox: Tuple[int, int, int, int],
        detected_bbox: Optional[Tuple[int, int, int, int]],
    ) -> ComponentPairComparison:
        """Compare a reference and test component ROI."""


def get_pcba_extension_feasibility(
    pcba_dir: Path = Path("datasets/assembled_pcb"),
) -> List[PCBAExtensionFeasibility]:
    """Report verified feasibility status for PCBA PatchCore and Siamese extensions."""
    tmpl_count = len(list((pcba_dir / "templates").glob("*.jpg"))) if (pcba_dir / "templates").exists() else 0
    xml_count = len(list((pcba_dir / "annotations").glob("*.xml"))) if (pcba_dir / "annotations").exists() else 0

    return [
        PCBAExtensionFeasibility(
            extension_name="PCBA PatchCore (Normal-Only Anomaly Detection)",
            implemented=False,
            feasible_with_current_data=False,
            available_normal_boards=tmpl_count,
            available_annotated_pairs=max(0, xml_count - 1),
            reason=(
                f"Only {tmpl_count} defect-free PCBA template board is available; "
                "insufficient independent board/lighting/lot variation to train a "
                "separate PCBA memory bank without overfitting. Bare PCB memory bank is never mixed."
            ),
        ),
        PCBAExtensionFeasibility(
            extension_name="Siamese Component ROI Comparison Network",
            implemented=False,
            feasible_with_current_data=False,
            available_normal_boards=tmpl_count,
            available_annotated_pairs=max(0, xml_count - 1),
            reason=(
                f"Only {max(0, xml_count - 1)} annotated template-test PCBA pair exists "
                "(60 template ROIs, 59 test ROIs from one board). Insufficient multi-board "
                "component pairs to train and validate a generalizable Siamese embedding model."
            ),
        ),
    ]
