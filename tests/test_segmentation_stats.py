import numpy as np
import pytest
from app.segmentation_stats import compute_mask_statistics, render_mask_statistics


def test_statistics_use_per_class_and_total_unions() -> None:
    masks = np.zeros((3, 4, 4), dtype=np.uint8)
    masks[0, 0, :2] = 1
    masks[1, 0, 1] = 1
    masks[1, 1, 1] = 1
    masks[2, 1, 1] = 1
    masks[2, 2, 2] = 1

    result = compute_mask_statistics(masks, [0, 0, 1], {0: "scratch", 1: "pit"}, (4, 4))

    assert result.detected_instances == 3
    assert result.total_mask_pixels == 4
    assert result.total_coverage_pct == pytest.approx(25.0)
    assert [(row.class_name, row.instances, row.mask_pixels) for row in result.classes] == [
        ("scratch", 2, 3),
        ("pit", 1, 2),
    ]
    assert result.classes[0].coverage_pct == pytest.approx(18.75)
    assert result.classes[1].coverage_pct == pytest.approx(12.5)


def test_statistics_resize_masks_to_source_image_pixels() -> None:
    masks = np.array([[[1, 0], [0, 0]]], dtype=np.uint8)

    result = compute_mask_statistics(masks, [3], ["a", "b", "c", "scale"], (4, 4))

    assert result.total_mask_pixels == 4
    assert result.total_coverage_pct == pytest.approx(25.0)
    assert result.classes[0].mask_pixels == 4


def test_no_detections_have_a_clear_empty_state() -> None:
    result = compute_mask_statistics(np.empty((0, 4, 4)), [], {}, (4, 4))

    rendered = render_mask_statistics(result, inference_ms=12.34)

    assert result.total_mask_pixels == 0
    assert "No defects detected" in rendered
    assert "12.3 ms" in rendered


def test_detections_without_masks_have_a_clear_warning() -> None:
    result = compute_mask_statistics(None, [0, 1], {0: "scratch", 1: "pit"}, (4, 4))

    rendered = render_mask_statistics(result, inference_ms=8.0)

    assert result.detected_instances == 2
    assert result.mask_instances == 0
    assert "2 detection(s)" in rendered
    assert "no segmentation masks" in rendered
