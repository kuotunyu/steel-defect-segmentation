import random

import numpy as np
import pytest
from scripts.convert_severstal_to_yolo import (
    polygon_to_label_line,
    rle_decode,
    rle_encode,
    stratified_split,
)


def test_rle_decode_uses_column_major_order() -> None:
    mask = rle_decode("1 2 4 1", height=2, width=3)

    expected = np.array([[1, 0, 0], [1, 1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(mask, expected)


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
    with pytest.raises(ValueError, match="shorter"):
        rle_decode("1 2 4", height=2, width=3)


def test_polygon_to_label_line_zero_indexes_and_clips_coordinates() -> None:
    polygon = np.array([[0, 0], [1600, 256], [-10, 300]])

    line = polygon_to_label_line(1, polygon)

    assert line == "0 0.000000 0.000000 1.000000 1.000000 0.000000 1.000000"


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
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == {image_id for ids in strata.values() for image_id in ids}
    assert len(val_ids) == 4
    for ids in strata.values():
        assert val_ids.intersection(ids)
