import json
import sys
from pathlib import Path

import pytest
from tools.build_public_export import build_public_export
from tools.release_audit import audit_release, build_manifest
from tools.release_audit import main as release_audit_main


def _write_policy(root: Path, extra_paths: list[str] | None = None) -> dict:
    (root / "release").mkdir(exist_ok=True)
    paths = ["README.md", "release/publication-allowlist.json", "release/manifest.json"]
    paths.extend(extra_paths or [])
    policy = {
        "schema_version": 1,
        "integrity_notice": "Hashes verify bytes only; they do not grant redistribution rights.",
        "files": [
            {
                "path": path,
                "category": "test-fixture",
                "license_basis": "project-authored test fixture",
            }
            for path in paths
        ],
    }
    (root / "release" / "publication-allowlist.json").write_text(
        json.dumps(policy, indent=2) + "\n", encoding="utf-8"
    )
    return policy


def _write_clean_release(root: Path, extra_paths: list[str] | None = None) -> dict:
    root.mkdir(exist_ok=True)
    (root / "README.md").write_text("# Synthetic release\n", encoding="utf-8")
    policy = _write_policy(root, extra_paths)
    manifest = build_manifest(root, policy)
    (root / "release" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return policy


def _refresh_manifest(root: Path, policy: dict) -> None:
    manifest = build_manifest(root, policy)
    (root / "release" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_clean_allowlisted_text_release_passes(tmp_path: Path) -> None:
    _write_clean_release(tmp_path)

    assert audit_release(tmp_path) == []


def test_unallowlisted_and_missing_files_fail_closed(tmp_path: Path) -> None:
    _write_clean_release(tmp_path)
    (tmp_path / "surprise.txt").write_text("not reviewed", encoding="utf-8")
    (tmp_path / "README.md").unlink()

    errors = audit_release(tmp_path)

    assert any("unallowlisted file: surprise.txt" in error for error in errors)
    assert any("allowlisted file missing: README.md" in error for error in errors)


@pytest.mark.parametrize(
    "relative_path",
    [
        "reports/sample.jpg",
        "reports/chart.png",
        "reports/demo.gif",
        "weights/model.pt",
        "weights/model.onnx",
        "data/train.csv",
        "datasets/archive.zip",
        "runs/results.txt",
        "reports/nested/weights/model.txt",
        "reports/artifacts/data/sample.txt",
        "models/model.safetensors",
        "models/model.pth",
        "models/model.ckpt",
    ],
)
def test_forbidden_artifact_paths_are_rejected(tmp_path: Path, relative_path: str) -> None:
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True)
    path.write_bytes(b"synthetic")
    policy = _write_clean_release(tmp_path, [relative_path])
    _refresh_manifest(tmp_path, policy)

    errors = audit_release(tmp_path)

    assert any(f"forbidden publication artifact: {relative_path}" in error for error in errors)


def test_git_lfs_pointer_is_rejected_even_with_a_text_extension(tmp_path: Path) -> None:
    pointer = tmp_path / "model.txt"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "size 42\n",
        encoding="utf-8",
    )
    policy = _write_clean_release(tmp_path, ["model.txt"])
    _refresh_manifest(tmp_path, policy)

    assert any("Git LFS pointer: model.txt" in error for error in audit_release(tmp_path))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("github_pat_" + "A" * 30, "secret-like content"),
        ("hf_" + "A" * 30, "secret-like content"),
        ("AKIA" + "A" * 16, "secret-like content"),
        ("ASIA" + "A" * 16, "secret-like content"),
        ("ghp_" + "A" * 36, "secret-like content"),
        ("gho_" + "A" * 36, "secret-like content"),
        ("ghu_" + "A" * 36, "secret-like content"),
        ("ghs_" + "A" * 36, "secret-like content"),
        ("ghr_" + "A" * 36, "secret-like content"),
        ("-----BEGIN " + "PRIVATE KEY-----", "secret-like content"),
        ("-----BEGIN ENCRYPTED " + "PRIVATE KEY-----", "secret-like content"),
        ("C:" + r"\Users\Alice\project", "personal absolute path"),
        ("C:/" + "Users/Alice/project", "personal absolute path"),
        ("/home/" + "alice/project", "personal absolute path"),
        ("/Users/" + "alice/project", "personal absolute path"),
    ],
)
def test_privacy_scan_rejects_secret_like_content_and_personal_paths(
    tmp_path: Path, content: str, message: str
) -> None:
    evidence = tmp_path / "evidence.txt"
    evidence.write_text(content, encoding="utf-8")
    policy = _write_clean_release(tmp_path, ["evidence.txt"])
    _refresh_manifest(tmp_path, policy)

    assert any(f"{message}: evidence.txt" in error for error in audit_release(tmp_path))


def test_credential_variable_names_without_values_are_allowed(tmp_path: Path) -> None:
    evidence = tmp_path / "instructions.txt"
    evidence.write_text("Read KAGGLE_API_TOKEN from the environment.\n", encoding="utf-8")
    policy = _write_clean_release(tmp_path, ["instructions.txt"])
    _refresh_manifest(tmp_path, policy)

    assert audit_release(tmp_path) == []


def test_notebook_outputs_and_execution_counts_are_rejected(tmp_path: Path) -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [{"name": "stdout", "output_type": "stream", "text": ["private\n"]}],
                "source": ["print('private')"],
            }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = tmp_path / "notebook.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    policy = _write_clean_release(tmp_path, ["notebook.ipynb"])
    _refresh_manifest(tmp_path, policy)

    errors = audit_release(tmp_path)

    assert any("notebook outputs present: notebook.ipynb" in error for error in errors)
    assert any("notebook execution counts present: notebook.ipynb" in error for error in errors)


def test_manifest_detects_byte_mutation_and_labels_hashes_as_non_authorization(tmp_path: Path) -> None:
    _write_clean_release(tmp_path)
    manifest = json.loads((tmp_path / "release" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["hash_semantics"] == {
        "purpose": "integrity_only",
        "authorization": "not_authorization",
    }
    assert "release/manifest.json" not in {entry["path"] for entry in manifest["files"]}

    (tmp_path / "README.md").write_text("mutated\n", encoding="utf-8")

    assert any("manifest drift: README.md" in error for error in audit_release(tmp_path))


def test_manifest_requires_category_and_license_basis(tmp_path: Path) -> None:
    policy = _write_clean_release(tmp_path)
    policy["files"][0]["license_basis"] = ""
    (tmp_path / "release" / "publication-allowlist.json").write_text(json.dumps(policy), encoding="utf-8")

    errors = audit_release(tmp_path)

    assert any("license_basis" in error for error in errors)


def test_update_manifest_cli_writes_platform_independent_lf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_clean_release(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["release_audit", "update-manifest", "--root", str(tmp_path)],
    )

    release_audit_main()

    assert b"\r\n" not in (tmp_path / "release" / "manifest.json").read_bytes()


def test_clean_export_copies_exact_bytes_and_refuses_existing_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "export"
    _write_clean_release(source)

    build_public_export(source, destination)

    assert audit_release(destination) == []
    assert (destination / "README.md").read_bytes() == (source / "README.md").read_bytes()
    assert sorted(path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()) == [
        "README.md",
        "release/manifest.json",
        "release/publication-allowlist.json",
    ]
    with pytest.raises(FileExistsError, match="destination already exists"):
        build_public_export(source, destination)
