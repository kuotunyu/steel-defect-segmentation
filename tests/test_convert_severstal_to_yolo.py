import json
import random

import cv2
import numpy as np
import pytest
from scripts.convert_severstal_to_yolo import (
    instance_to_polygon,
    mask_to_instances,
    polygon_to_label_line,
    rle_decode,
    rle_encode,
    stratified_split,
    validate_split_invariants,
    write_split_manifest,
)


def test_rle_decode_uses_column_major_order() -> None:
    mask = rle_decode("1 2 4 1", height=2, width=3)

    expected = np.array([[1, 0, 0], [1, 1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(
    ("rle", "expected"),
    [
        (
            "1 1 3 1 6 1",
            np.array([[1, 1, 0], [0, 0, 1]], dtype=np.uint8),
        ),
        ("6 1", np.array([[0, 0, 0], [0, 0, 1]], dtype=np.uint8)),
        ("1 6", np.ones((2, 3), dtype=np.uint8)),
        ("", np.zeros((2, 3), dtype=np.uint8)),
    ],
)
def test_rle_decode_handles_literal_image_boundaries(rle: str, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(rle_decode(rle, height=2, width=3), expected)


def test_rle_roundtrip_preserves_separate_runs() -> None:
    mask = np.array(
        [
            [1, 0, 1],
            [1, 1, 0],
        ],
        dtype=np.uint8,
    )

    encoded = rle_encode(mask)

    assert encoded == "1 2 4 2"
    np.testing.assert_array_equal(rle_decode(encoded, height=2, width=3), mask)


def test_rle_encode_handles_an_empty_mask() -> None:
    assert rle_encode(np.zeros((2, 3), dtype=np.uint8)) == ""


def test_rle_decode_rejects_an_incomplete_start_length_pair() -> None:
    with pytest.raises(ValueError, match="start/length pairs"):
        rle_decode("1 2 4", height=2, width=3)


@pytest.mark.parametrize(
    ("rle", "message"),
    [
        ("one 2", "integers"),
        ("0 1", "positive"),
        ("1 0", "positive"),
        ("1 -1", "positive"),
        ("7 1", "exceeds mask size"),
        ("6 2", "exceeds mask size"),
        ("3 2 2 1", "strictly ordered"),
        ("1 3 3 1", "overlap"),
        ("1 1 2 1", "adjacent"),
    ],
)
def test_rle_decode_rejects_malformed_or_noncanonical_runs(rle: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rle_decode(rle, height=2, width=3)


@pytest.mark.parametrize(("height", "width"), [(0, 3), (2, 0), (-1, 3), (2, -1)])
def test_rle_decode_rejects_nonpositive_dimensions(height: int, width: int) -> None:
    with pytest.raises(ValueError, match="dimensions must be positive"):
        rle_decode("1 1", height=height, width=width)


def test_polygon_to_label_line_zero_indexes_and_normalizes_valid_boundary_coordinates() -> None:
    polygon = np.array([[0, 0], [1599, 255], [1, 255]])

    line = polygon_to_label_line(1, polygon)

    assert line == "0 0.000000 0.000000 0.999375 0.996094 0.000625 0.996094"


@pytest.mark.parametrize(
    "invalid_point",
    [(-1, 0), (1600, 0), (0, -1), (0, 256)],
)
def test_polygon_to_label_line_rejects_out_of_image_coordinates(
    invalid_point: tuple[int, int],
) -> None:
    polygon = np.array([[0, 0], [1, 0], invalid_point])

    with pytest.raises(ValueError, match="inside the 1600x256 image"):
        polygon_to_label_line(1, polygon)


def test_mask_to_instances_uses_eight_connectivity_for_diagonal_pixels() -> None:
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1, 1] = 1
    mask[2, 2] = 1

    instances, dropped, with_holes = mask_to_instances(mask, min_area=1)

    assert len(instances) == 1
    assert int(instances[0].sum()) == 2
    assert dropped == 0
    assert with_holes == 0


def test_mask_to_instances_separates_islands_and_drops_small_fragments() -> None:
    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[0, 0] = 1
    mask[3:5, 3:5] = 1

    instances, dropped, with_holes = mask_to_instances(mask, min_area=2)

    assert len(instances) == 1
    assert int(instances[0].sum()) == 4
    assert dropped == 1
    assert with_holes == 0


def test_mask_to_instances_counts_a_hole_bearing_component() -> None:
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    mask[2:5, 2:5] = 0

    instances, dropped, with_holes = mask_to_instances(mask, min_area=1)

    assert len(instances) == 1
    assert dropped == 0
    assert with_holes == 1


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((1, 2, 3), dtype=np.uint8),
        np.array([[0, 2], [0, 1]], dtype=np.uint8),
        np.empty((0, 3), dtype=np.uint8),
    ],
)
def test_mask_to_instances_rejects_invalid_masks(mask: np.ndarray) -> None:
    with pytest.raises(ValueError, match="2-D binary mask"):
        mask_to_instances(mask, min_area=1)


def test_mask_to_instances_rejects_nonpositive_min_area() -> None:
    with pytest.raises(ValueError, match="min_area must be positive"):
        mask_to_instances(np.ones((2, 2), dtype=np.uint8), min_area=0)


def test_instance_to_polygon_returns_rectangle_outer_contour() -> None:
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1

    polygon = instance_to_polygon(mask)

    assert polygon is not None
    assert {tuple(point) for point in polygon.tolist()} == {(1, 1), (1, 3), (3, 1), (3, 3)}


def test_instance_to_polygon_rejects_a_single_pixel_as_degenerate() -> None:
    mask = np.zeros((3, 3), dtype=np.uint8)
    mask[1, 1] = 1

    assert instance_to_polygon(mask) is None


def test_instance_to_polygon_rejects_a_nonbinary_mask_before_opencv() -> None:
    mask = np.array([[0, 2], [1, 0]], dtype=np.uint8)

    with pytest.raises(ValueError, match="2-D binary mask"):
        instance_to_polygon(mask)


def test_instance_to_polygon_outer_contour_is_lossy_for_holes() -> None:
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    mask[2:5, 2:5] = 0

    polygon = instance_to_polygon(mask)

    assert polygon is not None
    reconstructed = np.zeros_like(mask)
    cv2.fillPoly(reconstructed, [polygon.reshape(-1, 1, 2)], 1)
    assert mask[3, 3] == 0
    assert reconstructed[3, 3] == 1


def test_instance_to_polygon_selects_largest_contour_for_disconnected_input() -> None:
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    mask[4:8, 4:8] = 1

    polygon = instance_to_polygon(mask)

    assert polygon is not None
    assert int(polygon[:, 0].min()) == 4
    assert int(polygon[:, 1].min()) == 4


@pytest.mark.parametrize("class_id", [0, 5])
def test_polygon_to_label_line_rejects_invalid_class_ids(class_id: int) -> None:
    polygon = np.array([[0, 0], [1, 0], [1, 1]])

    with pytest.raises(ValueError, match="class_id must be in 1..4"):
        polygon_to_label_line(class_id, polygon)


@pytest.mark.parametrize(
    "polygon",
    [
        np.array([0, 0, 1, 0, 1, 1]),
        np.array([[0, 0], [1, 1]]),
        np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1]]),
    ],
)
def test_polygon_to_label_line_rejects_invalid_shapes(polygon: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"shape \(N, 2\).+three points"):
        polygon_to_label_line(1, polygon)


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_polygon_to_label_line_rejects_nonfinite_coordinates(nonfinite: float) -> None:
    polygon = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, nonfinite]])

    with pytest.raises(ValueError, match="finite"):
        polygon_to_label_line(1, polygon)


def test_stratified_split_is_deterministic_and_keeps_strata_represented() -> None:
    strata = {
        "1": [f"class1-{i}" for i in range(10)],
        "1,2": [f"combo-{i}" for i in range(5)],
        "neg": [f"negative-{i}" for i in range(4)],
    }

    first = stratified_split(strata, val_frac=0.2, rng=random.Random(42))
    second = stratified_split(strata, val_frac=0.2, rng=random.Random(42))
    train_ids, val_ids = first

    assert first == second
    assert val_ids == {"class1-3", "class1-7", "combo-1", "negative-1"}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == {image_id for ids in strata.values() for image_id in ids}
    assert len(val_ids) == 4
    for ids in strata.values():
        assert val_ids.intersection(ids)


def test_stratified_split_represents_rare_strata_only_when_large_enough() -> None:
    strata = {
        "rare": [f"rare-{i}" for i in range(5)],
        "tiny": [f"tiny-{i}" for i in range(4)],
    }

    train_ids, val_ids = stratified_split(strata, val_frac=0.01, rng=random.Random(7))

    assert len(val_ids.intersection(strata["rare"])) == 1
    assert not val_ids.intersection(strata["tiny"])
    assert train_ids | val_ids == {image_id for ids in strata.values() for image_id in ids}


@pytest.mark.parametrize(
    ("strata", "message"),
    [
        ({"one": ["same.jpg", "same.jpg"]}, "duplicate image IDs in strata: same.jpg"),
        ({"one": ["same.jpg"], "two": ["same.jpg"]}, "duplicate image IDs in strata: same.jpg"),
        ({"one": ["  "]}, "blank image IDs"),
    ],
)
def test_stratified_split_rejects_ambiguous_input_membership(strata: dict[str, list[str]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stratified_split(strata, val_frac=0.2, rng=random.Random(42))


@pytest.mark.parametrize("val_frac", [0.0, 1.0, -0.1, 1.1])
def test_stratified_split_rejects_invalid_validation_fraction(val_frac: float) -> None:
    with pytest.raises(ValueError, match="val_frac must be between 0 and 1"):
        stratified_split({"one": ["image.jpg"]}, val_frac=val_frac, rng=random.Random(42))


@pytest.mark.parametrize(
    ("train_ids", "val_ids", "message"),
    [
        ({"a.jpg", "b.jpg"}, {"b.jpg"}, "train/val overlap: b.jpg"),
        ({"a.jpg"}, set(), "missing from split: b.jpg"),
        ({"a.jpg", "b.jpg", "extra.jpg"}, set(), "unexpected split IDs: extra.jpg"),
    ],
)
def test_validate_split_invariants_rejects_leakage_or_membership_drift(
    train_ids: set[str], val_ids: set[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_split_invariants({"one": ["a.jpg", "b.jpg"]}, train_ids, val_ids)


def test_write_split_manifest_records_canonical_membership_evidence(tmp_path) -> None:
    strata = {"1": ["a.jpg", "b.jpg"], "neg": ["negative.jpg"]}
    train_ids = {"negative.jpg", "a.jpg"}
    val_ids = {"b.jpg"}
    path = tmp_path / "split_manifest.json"

    write_split_manifest(
        path,
        seed=42,
        val_frac=0.2,
        strata=strata,
        train_ids=train_ids,
        val_ids=val_ids,
    )

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest == {
        "schema_version": 1,
        "integrity_notice": "SHA-256 identifies split membership; it is not redistribution authorization.",
        "seed": 42,
        "val_frac": 0.2,
        "counts": {"train": 2, "val": 1, "total": 3},
        "strata": {
            "1": {"total": 2, "train": 1, "val": 1},
            "neg": {"total": 1, "train": 1, "val": 0},
        },
        "train_ids": ["a.jpg", "negative.jpg"],
        "val_ids": ["b.jpg"],
        "membership_sha256": "f96abbbd8468df88049441a19fe6450bb7b13a373c94b39e954d299fc3585f5c",
    }
