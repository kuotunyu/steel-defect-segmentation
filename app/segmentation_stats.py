"""Pure helpers for summarising instance-segmentation masks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassMaskStatistics:
    """Union-mask statistics for one predicted class."""

    class_id: int
    class_name: str
    instances: int
    mask_pixels: int
    coverage_pct: float


@dataclass(frozen=True)
class MaskStatistics:
    """Per-class and total mask statistics for one image."""

    classes: tuple[ClassMaskStatistics, ...]
    detected_instances: int
    mask_instances: int
    total_mask_pixels: int
    total_coverage_pct: float
    image_pixels: int


def _class_name(class_id: int, names: Mapping[int, str] | Sequence[str]) -> str:
    if isinstance(names, Mapping):
        return str(names.get(class_id, f"class_{class_id}"))
    if 0 <= class_id < len(names):
        return str(names[class_id])
    return f"class_{class_id}"


def _resize_binary_masks(masks: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize binary masks with nearest-neighbour sampling, using NumPy only."""
    source_height, source_width = masks.shape[1:]
    if (source_height, source_width) == (height, width):
        return masks

    y_indices = np.minimum(
        ((np.arange(height) + 0.5) * source_height / height).astype(int),
        source_height - 1,
    )
    x_indices = np.minimum(
        ((np.arange(width) + 0.5) * source_width / width).astype(int),
        source_width - 1,
    )
    return masks[:, y_indices][:, :, x_indices]


def compute_mask_statistics(
    masks: np.ndarray | None,
    class_ids: Sequence[int] | np.ndarray,
    class_names: Mapping[int, str] | Sequence[str],
    image_shape: tuple[int, int],
) -> MaskStatistics:
    """Compute per-class unions and an all-class union in source-image pixels.

    Per-class mask area is the union of that class's instances, so overlapping
    instances are not double-counted. ``total_mask_pixels`` is the union across
    every predicted mask and likewise never double-counts overlap.
    """
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")

    ids = np.asarray(class_ids, dtype=np.int64).reshape(-1)
    image_pixels = height * width
    if masks is None:
        return MaskStatistics((), len(ids), 0, 0, 0.0, image_pixels)

    binary_masks = np.asarray(masks)
    if binary_masks.ndim == 2:
        binary_masks = binary_masks[np.newaxis, ...]
    if binary_masks.ndim != 3:
        raise ValueError("masks must have shape (instances, height, width)")
    if binary_masks.shape[0] != len(ids):
        raise ValueError("the number of masks must match the number of class IDs")
    if binary_masks.shape[1] == 0 or binary_masks.shape[2] == 0:
        raise ValueError("mask dimensions must be positive")
    if binary_masks.shape[0] == 0:
        return MaskStatistics((), 0, 0, 0, 0.0, image_pixels)

    binary_masks = _resize_binary_masks(binary_masks > 0.5, height, width)
    rows: list[ClassMaskStatistics] = []
    for class_id in sorted(np.unique(ids)):
        class_union = np.any(binary_masks[ids == class_id], axis=0)
        pixels = int(np.count_nonzero(class_union))
        rows.append(
            ClassMaskStatistics(
                class_id=int(class_id),
                class_name=_class_name(int(class_id), class_names),
                instances=int(np.count_nonzero(ids == class_id)),
                mask_pixels=pixels,
                coverage_pct=pixels / image_pixels * 100,
            )
        )

    total_pixels = int(np.count_nonzero(np.any(binary_masks, axis=0)))
    return MaskStatistics(
        classes=tuple(rows),
        detected_instances=len(ids),
        mask_instances=binary_masks.shape[0],
        total_mask_pixels=total_pixels,
        total_coverage_pct=total_pixels / image_pixels * 100,
        image_pixels=image_pixels,
    )


def render_mask_statistics(
    statistics: MaskStatistics,
    inference_ms: float,
    model_call_ms: float | None = None,
) -> str:
    """Render statistics as compact Markdown for the Gradio result panel."""
    timing = f"**Inference:** {inference_ms:.1f} ms"
    if model_call_ms is not None:
        timing += f" · **End-to-end model call:** {model_call_ms:.1f} ms"
    if statistics.detected_instances == 0:
        return f"### Defect statistics\n\nNo defects detected.\n\n{timing}"
    if statistics.mask_instances == 0:
        return (
            "### Defect statistics\n\n"
            f"{statistics.detected_instances} detection(s) were returned, but no segmentation masks were available.\n\n"
            f"{timing}"
        )

    lines = [
        "### Defect statistics",
        "",
        "| Defect class | Instances | Union mask area | Image coverage |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row.class_name} | {row.instances} | {row.mask_pixels:,} px | {row.coverage_pct:.2f}% |"
        for row in statistics.classes
    )
    lines.extend(
        [
            "",
            f"**Total:** {statistics.detected_instances} instance(s) · "
            f"{statistics.total_mask_pixels:,} union-mask pixels · "
            f"{statistics.total_coverage_pct:.2f}% image coverage",
            "",
            timing,
            "",
            "Coverage describes predicted mask area; it is not a production pass/fail decision.",
        ]
    )
    return "\n".join(lines)
