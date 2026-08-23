"""Immutable coordinates and integrity checks for the optional HF model artifact."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable
from pathlib import Path

HF_MODEL_REPO = "steven0226/steel-defect-segmentation"
HF_MODEL_FILE = "steel_defect_yolo26s_seg_best.onnx"
HF_MODEL_REVISION = "992bcbfbe53013eb0e3efbaba3356d6eb52f7152"
HF_MODEL_SHA256 = "6571dd111fb331d27b2c844312c328d348172df9b5029cf2a554a6ea56b9ae19"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_pinned_artifact(
    local_path: Path,
    *,
    downloader: Callable[..., str],
    repo_id: str,
    filename: str,
    revision: str,
    expected_sha256: str,
) -> Path:
    """Keep an existing user path or download and verify an immutable artifact."""
    if local_path.exists():
        return local_path
    downloaded = Path(downloader(repo_id=repo_id, filename=filename, revision=revision))
    actual_sha256 = _sha256(downloaded)
    if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
        raise ValueError(
            f"Downloaded model SHA-256 mismatch: expected {expected_sha256.lower()}, found {actual_sha256}"
        )
    return downloaded
