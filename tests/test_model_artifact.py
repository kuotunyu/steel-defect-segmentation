import hashlib
from pathlib import Path

import pytest
from app.model_artifact import resolve_pinned_artifact


def test_existing_local_artifact_is_left_untouched(tmp_path: Path) -> None:
    local_path = tmp_path / "custom.pt"
    local_path.write_bytes(b"user-supplied")

    def downloader(**kwargs):
        raise AssertionError(f"downloader must not be called: {kwargs}")

    result = resolve_pinned_artifact(
        local_path,
        downloader=downloader,
        repo_id="owner/model",
        filename="model.onnx",
        revision="revision",
        expected_sha256="0" * 64,
    )

    assert result == local_path
    assert result.read_bytes() == b"user-supplied"


def test_download_is_revision_pinned_and_checksum_verified(tmp_path: Path) -> None:
    downloaded = tmp_path / "downloaded.onnx"
    downloaded.write_bytes(b"synthetic model bytes")
    calls = []

    def downloader(**kwargs):
        calls.append(kwargs)
        return str(downloaded)

    result = resolve_pinned_artifact(
        tmp_path / "missing.onnx",
        downloader=downloader,
        repo_id="steven0226/steel-defect-segmentation",
        filename="steel_defect_yolo26s_seg_best.onnx",
        revision="992bcbfbe53013eb0e3efbaba3356d6eb52f7152",
        expected_sha256=hashlib.sha256(b"synthetic model bytes").hexdigest(),
    )

    assert result == downloaded
    assert calls == [
        {
            "repo_id": "steven0226/steel-defect-segmentation",
            "filename": "steel_defect_yolo26s_seg_best.onnx",
            "revision": "992bcbfbe53013eb0e3efbaba3356d6eb52f7152",
        }
    ]


def test_downloaded_artifact_checksum_mismatch_fails_closed(tmp_path: Path) -> None:
    downloaded = tmp_path / "downloaded.onnx"
    downloaded.write_bytes(b"wrong bytes")

    def downloader(**kwargs):
        return str(downloaded)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_pinned_artifact(
            tmp_path / "missing.onnx",
            downloader=downloader,
            repo_id="owner/model",
            filename="model.onnx",
            revision="immutable-revision",
            expected_sha256="0" * 64,
        )
