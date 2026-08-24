"""Fail-closed publication allowlist, privacy, notebook, and manifest audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any

POLICY_PATH = "release/publication-allowlist.json"
MANIFEST_PATH = "release/manifest.json"
IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "public-export",
    "release-audit-output",
}
FORBIDDEN_TOP_DIRECTORIES = {"data", "datasets", "runs", "weights"}
FORBIDDEN_SUFFIXES = {
    ".7z",
    ".bmp",
    ".engine",
    ".gif",
    ".gz",
    ".jpeg",
    ".jpg",
    ".npy",
    ".npz",
    ".onnx",
    ".pickle",
    ".pkl",
    ".png",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".tar",
    ".tif",
    ".tiff",
    ".zip",
}
SECRET_PATTERNS = (
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"A(?:KI|SI)A[A-Z0-9]{16}"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
)
PERSONAL_PATH_PATTERNS = (
    re.compile(r"(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s]+"),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    if "\\" in value:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or value != path.as_posix():
        return None
    return value


def _policy_entries(policy: dict[str, Any]) -> tuple[dict[str, dict[str, str]], list[str]]:
    errors: list[str] = []
    entries: dict[str, dict[str, str]] = {}
    for index, entry in enumerate(policy.get("files", [])):
        path = _safe_relative_path(entry.get("path")) if isinstance(entry, dict) else None
        if path is None:
            errors.append(f"publication allowlist entry {index}: invalid path")
            continue
        if path in entries:
            errors.append(f"publication allowlist: duplicate path {path}")
            continue
        category = entry.get("category")
        license_basis = entry.get("license_basis")
        if not isinstance(category, str) or not category.strip():
            errors.append(f"publication allowlist {path}: category is required")
        if not isinstance(license_basis, str) or not license_basis.strip():
            errors.append(f"publication allowlist {path}: license_basis is required")
        entries[path] = {"category": category or "", "license_basis": license_basis or ""}
    return entries, errors


def _walk_release_files(root: Path) -> tuple[set[str], list[str]]:
    files: set[str] = set()
    errors: list[str] = []
    for current, directories, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        kept_directories = []
        for directory in directories:
            path = current_path / directory
            relative = path.relative_to(root).as_posix()
            if directory in IGNORED_DIRECTORIES:
                continue
            if path.is_symlink():
                errors.append(f"symlink is not publishable: {relative}")
                continue
            kept_directories.append(directory)
        directories[:] = kept_directories
        for filename in filenames:
            path = current_path / filename
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                errors.append(f"symlink is not publishable: {relative}")
                continue
            files.add(relative)
    return files, errors


def _forbidden_artifact(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return any(part.lower() in FORBIDDEN_TOP_DIRECTORIES for part in parts) or (
        PurePosixPath(path).suffix.lower() in FORBIDDEN_SUFFIXES
    )


def _scan_text(path: Path, relative: str) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [f"non-text file without an approved binary type: {relative}"]
    errors: list[str] = []
    if text.startswith("version https://git-lfs.github.com/spec/v1\n"):
        errors.append(f"Git LFS pointer: {relative}")
    if any(pattern.search(text) for pattern in SECRET_PATTERNS):
        errors.append(f"secret-like content: {relative}")
    if any(pattern.search(text) for pattern in PERSONAL_PATH_PATTERNS):
        errors.append(f"personal absolute path: {relative}")
    return errors


def _scan_notebook(path: Path, relative: str) -> list[str]:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"invalid notebook JSON: {relative}: {exc}"]
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    errors = []
    if any(cell.get("outputs") for cell in code_cells):
        errors.append(f"notebook outputs present: {relative}")
    if any(cell.get("execution_count") is not None for cell in code_cells):
        errors.append(f"notebook execution counts present: {relative}")
    return errors


def build_manifest(root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    """Build a non-recursive integrity manifest from a validated policy."""
    root = root.resolve()
    entries, errors = _policy_entries(policy)
    if errors:
        raise ValueError("; ".join(errors))
    manifest_files = []
    for relative in sorted(entries):
        if relative == MANIFEST_PATH:
            continue
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"allowlisted file missing: {relative}")
        manifest_files.append(
            {
                "path": relative,
                "sha256": _sha256(path),
                "size": path.stat().st_size,
                **entries[relative],
            }
        )
    return {
        "schema_version": 1,
        "hash_semantics": {"purpose": "integrity_only", "authorization": "not_authorization"},
        "self_excluded_path": MANIFEST_PATH,
        "files": manifest_files,
    }


def _audit_manifest(
    root: Path, manifest: dict[str, Any], policy_entries: dict[str, dict[str, str]]
) -> list[str]:
    errors: list[str] = []
    if manifest.get("hash_semantics") != {
        "purpose": "integrity_only",
        "authorization": "not_authorization",
    }:
        errors.append("manifest hash_semantics must say integrity_only and not_authorization")
    if manifest.get("self_excluded_path") != MANIFEST_PATH:
        errors.append(f"manifest self_excluded_path must be {MANIFEST_PATH}")
    manifest_entries: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("files", []):
        relative = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(relative, str):
            errors.append("manifest entry has invalid path")
            continue
        if relative in manifest_entries:
            errors.append(f"manifest duplicate path: {relative}")
            continue
        manifest_entries[relative] = entry
    expected_paths = set(policy_entries) - {MANIFEST_PATH}
    for relative in sorted(expected_paths - set(manifest_entries)):
        errors.append(f"manifest entry missing: {relative}")
    for relative in sorted(set(manifest_entries) - expected_paths):
        errors.append(f"manifest contains unallowlisted entry: {relative}")
    for relative in sorted(expected_paths & set(manifest_entries)):
        path = root / relative
        if not path.is_file():
            continue
        entry = manifest_entries[relative]
        policy = policy_entries[relative]
        if entry.get("category") != policy["category"]:
            errors.append(f"manifest category drift: {relative}")
        if entry.get("license_basis") != policy["license_basis"]:
            errors.append(f"manifest license_basis drift: {relative}")
        if entry.get("size") != path.stat().st_size or entry.get("sha256") != _sha256(path):
            errors.append(f"manifest drift: {relative}")
    return errors


def audit_release(root: Path) -> list[str]:
    """Return all publication-gate errors for a repository or clean export."""
    root = root.resolve()
    errors: list[str] = []
    try:
        policy = json.loads((root / POLICY_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {POLICY_PATH}: {exc}"]
    policy_entries, policy_errors = _policy_entries(policy)
    errors.extend(policy_errors)
    actual_files, walk_errors = _walk_release_files(root)
    errors.extend(walk_errors)
    allowed_files = set(policy_entries)
    errors.extend(f"unallowlisted file: {path}" for path in sorted(actual_files - allowed_files))
    errors.extend(f"allowlisted file missing: {path}" for path in sorted(allowed_files - actual_files))

    for relative in sorted(actual_files & allowed_files):
        path = root / relative
        if _forbidden_artifact(relative):
            errors.append(f"forbidden publication artifact: {relative}")
            continue
        errors.extend(_scan_text(path, relative))
        if path.suffix.lower() == ".ipynb":
            errors.extend(_scan_notebook(path, relative))

    try:
        manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"cannot read {MANIFEST_PATH}: {exc}")
    else:
        errors.extend(_audit_manifest(root, manifest, policy_entries))
    return sorted(set(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check")
    check_parser.add_argument("--root", type=Path, default=Path("."))
    update_parser = subparsers.add_parser("update-manifest")
    update_parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "update-manifest":
        policy = json.loads((root / POLICY_PATH).read_text(encoding="utf-8"))
        manifest = build_manifest(root, policy)
        (root / MANIFEST_PATH).write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Updated {MANIFEST_PATH} with {len(manifest['files'])} entries.")
        return
    errors = audit_release(root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print("Release allowlist, privacy, notebook, and manifest checks passed.")


if __name__ == "__main__":
    main()
