import json
from pathlib import Path

import pytest
from tools.verify_claims import verify_repository_claims


def _write_fixture(root: Path) -> None:
    (root / "reports").mkdir(parents=True)
    (root / "release").mkdir()
    (root / "reports" / "eval_results.md").write_text(
        """# Evaluation report

**Overall — mask mAP50: 0.5869, mask mAP50-95: 0.2324** (box mAP50: 0.6586, box mAP50-95: 0.3428)

| class | images | instances | mask P | mask R | mask mAP50 | mask mAP50-95 | box mAP50 | box mAP50-95 |
|-------|-------:|----------:|-------:|-------:|-----------:|--------------:|----------:|-------------:|
| defect_1 | 90 | 293 | 0.6013 | 0.4642 | 0.5370 | 0.1728 | 0.5989 | 0.2644 |
""",
        encoding="utf-8",
    )
    (root / "reports" / "dataset_stats.md").write_text(
        """# Dataset stats

- seed: 42, val_frac: 0.1, neg_ratio: 0.1, min_area: 16px
- kept: 6598 train / 734 val images (negatives: 599 train / 67 val)

| class | train imgs | val imgs | train instances | val instances | dropped <min_area | instances w/ holes |
|-------|-----------:|---------:|----------------:|--------------:|------------------:|-------------------:|
| defect_1 | 807 | 90 | 2789 | 293 | 0 | 17 |
""",
        encoding="utf-8",
    )
    (root / "reports" / "benchmark.md").write_text(
        """# Benchmark

- imgsz=1024, batch=1, warmup=10, iters=100

| device | mean (ms) | p50 (ms) | p95 (ms) |
|--------|----------:|---------:|---------:|
| GPU (CUDAExecutionProvider) | 8.04 | 8.08 | 8.46 |
| CPU (CPUExecutionProvider) | 167.39 | 166.70 | 179.35 |
""",
        encoding="utf-8",
    )
    (root / "reports" / "training_results.csv").write_text(
        "epoch,metrics/mAP50(M),metrics/mAP50-95(M)\n"
        "1,0.50,0.20\n"
        "2,0.55,0.25\n",
        encoding="utf-8",
    )
    claims = {
        "schema_version": 1,
        "claims": [
            {
                "id": "dataset.split_summary",
                "status": "historical-unreproduced",
                "value": {"seed": 42, "train_images": 6598, "val_images": 734},
                "evidence": ["reports/dataset_stats.md"],
                "limitations": "The historical split membership is unavailable.",
                "publication_wording": "Historical split counts; conversion was not rerun.",
            },
            {
                "id": "metrics.baseline_eval",
                "status": "historical-unreproduced",
                "value": {
                    "mask_map50": "0.5869",
                    "mask_map50_95": "0.2324",
                    "box_map50": "0.6586",
                    "box_map50_95": "0.3428",
                },
                "evidence": ["reports/eval_results.md"],
                "limitations": "The evaluation was not rerun.",
                "publication_wording": "Historical metrics; they were not rerun.",
            },
            {
                "id": "metrics.baseline_per_class",
                "status": "historical-unreproduced",
                "value": {
                    "defect_1": {
                        "val_images": 90,
                        "val_instances": 293,
                        "mask_map50": "0.5370",
                        "mask_map50_95": "0.1728",
                    }
                },
                "evidence": ["reports/eval_results.md", "reports/dataset_stats.md"],
                "limitations": "The evaluation was not rerun.",
                "publication_wording": "Historical per-class metrics only.",
            },
            {
                "id": "benchmark.onnx_latency",
                "status": "historical-unreproduced",
                "value": {
                    "imgsz": 1024,
                    "batch": 1,
                    "warmup": 10,
                    "iters": 100,
                    "gpu": {"mean_ms": "8.04", "p50_ms": "8.08", "p95_ms": "8.46"},
                    "cpu": {"mean_ms": "167.39", "p50_ms": "166.70", "p95_ms": "179.35"},
                },
                "evidence": ["reports/benchmark.md"],
                "limitations": "Raw benchmark samples are unavailable.",
                "publication_wording": "Historical benchmark; it was not rerun.",
            },
            {
                "id": "training.baseline_log",
                "status": "verified-static",
                "value": {"rows": 2, "max_mask_map50_95_epoch": 2, "max_mask_map50_95": "0.25"},
                "evidence": ["reports/training_results.csv"],
                "limitations": "This verifies CSV contents only.",
                "publication_wording": "The committed CSV has two rows.",
            },
            {
                "id": "hf.model_revision",
                "status": "verified-external-metadata",
                "value": {
                    "main_revision": "992bcbfbe53013eb0e3efbaba3356d6eb52f7152",
                    "onnx_lfs_sha256": "6571dd111fb331d27b2c844312c328d348172df9b5029cf2a554a6ea56b9ae19",
                    "onnx_size": 42055906,
                    "pt_lfs_sha256": "b58dd904b9760f2c493bb37d2897deabd7035111495cc45eb414ab8d4e04f914",
                    "pt_size": 23329949,
                },
                "evidence": ["release/huggingface-evidence.json"],
                "limitations": "Metadata only; no model file was downloaded.",
                "publication_wording": "Pin the immutable model revision.",
            },
        ],
    }
    governance_claims = {
        "metrics.weighted_eval": "historical-unreproduced",
        "metrics.weighted_per_class": "historical-unreproduced",
        "training.weighted_log": "verified-static",
        "linkage.hf_model_to_reports": "blocked",
        "split.historical_membership": "blocked",
        "converter.synthetic_contracts": "verified-static",
        "redistribution.image_artifacts": "excluded",
        "license.repository": "verified-static",
        "license.ultralytics_model": "verified-external-metadata",
    }
    for claim_id, status in governance_claims.items():
        value = None
        if claim_id == "metrics.weighted_eval":
            value = {
                "mask_map50": "0.5599",
                "mask_map50_95": "0.2156",
                "box_map50": "0.6221",
                "box_map50_95": "0.3188",
            }
        elif claim_id == "license.repository":
            value = {
                "spdx": "AGPL-3.0-only",
                "license_sha256": "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0",
            }
        if status == "historical-unreproduced":
            wording = "Historical evidence only; it was not rerun."
        elif status == "blocked":
            wording = "Do not publish this as a verified claim."
        elif status == "excluded":
            wording = "Image artifacts are not included."
        else:
            wording = "Static or external metadata boundary is documented."
        evidence = ["LICENSE", "pyproject.toml"] if claim_id == "license.repository" else []
        claims["claims"].append(
            {
                "id": claim_id,
                "status": status,
                "value": value,
                "evidence": evidence,
                "limitations": "Synthetic fixture limitation.",
                "publication_wording": wording,
            }
        )
    (root / "release" / "claims.json").write_text(json.dumps(claims), encoding="utf-8")
    hf_evidence = {
        "main_revision": "992bcbfbe53013eb0e3efbaba3356d6eb52f7152",
        "files": [
            {
                "path": "steel_defect_yolo26s_seg_best.onnx",
                "lfs_sha256": "6571dd111fb331d27b2c844312c328d348172df9b5029cf2a554a6ea56b9ae19",
                "size": 42055906,
            },
            {
                "path": "steel_defect_yolo26s_seg_best.pt",
                "lfs_sha256": "b58dd904b9760f2c493bb37d2897deabd7035111495cc45eb414ab8d4e04f914",
                "size": 23329949,
            },
        ],
    }
    (root / "release" / "huggingface-evidence.json").write_text(json.dumps(hf_evidence), encoding="utf-8")
    (root / "README.md").write_text(
        "Historical reports contain **historical, unreproduced observations**, "
        "not current-version performance guarantees.\n"
        "Baseline mask mAP50 **0.5869**; mask mAP50-95 **0.2324**.\n"
        "Weighted mask mAP50 **0.5599**; mask mAP50-95 **0.2156**.\n"
        "GPU mean **8.04 ms**; p95 **8.46 ms**.\n"
        "CPU mean **167.39 ms**; p95 **179.35 ms**.\n"
        "The baseline CSV contains 2 epoch rows; maximum 0.25 at epoch 2.\n"
        "The artifact-to-report linkage is **blocked**.\n"
        "Source-only publication: **GO** within the allowlist and **NO-GO** for excluded artifacts.\n",
        encoding="utf-8",
    )
    (root / "LICENSE").write_bytes(Path("LICENSE").read_bytes())
    (root / "pyproject.toml").write_bytes(Path("pyproject.toml").read_bytes())
    allowlisted_paths = [
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "reports/benchmark.md",
        "reports/dataset_stats.md",
        "reports/eval_results.md",
        "reports/training_results.csv",
        "release/claims.json",
        "release/huggingface-evidence.json",
    ]
    policy = {"files": [{"path": path} for path in allowlisted_paths]}
    (root / "release" / "publication-allowlist.json").write_text(json.dumps(policy), encoding="utf-8")


def test_matching_static_evidence_has_no_errors(tmp_path: Path) -> None:
    _write_fixture(tmp_path)

    assert verify_repository_claims(tmp_path) == []


@pytest.mark.parametrize(
    ("relative_path", "old", "new", "expected_error"),
    [
        ("reports/eval_results.md", "mask mAP50: 0.5869", "mask mAP50: 0.9999", "mask_map50"),
        ("reports/eval_results.md", "0.5370 | 0.1728", "0.5370 | 0.9999", "defect_1.mask_map50_95"),
        ("reports/benchmark.md", "167.39", "999.99", "cpu.mean_ms"),
        ("reports/dataset_stats.md", "6598 train / 734 val", "6598 train / 999 val", "val_images"),
        (
            "release/huggingface-evidence.json",
            "6571dd111fb331d27b2c844312c328d348172df9b5029cf2a554a6ea56b9ae19",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "onnx_lfs_sha256",
        ),
    ],
)
def test_static_evidence_mutations_are_reported(
    tmp_path: Path, relative_path: str, old: str, new: str, expected_error: str
) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / relative_path
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any(expected_error in error for error in errors), errors


def test_candidate_committed_claims_match_their_static_evidence() -> None:
    assert verify_repository_claims(Path(".")) == []


def test_claim_evidence_paths_must_exist(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "release" / "claims.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["claims"][0]["evidence"] = ["reports/missing.md"]
    path.write_text(json.dumps(document), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("dataset.split_summary.evidence missing: reports/missing.md" in error for error in errors)


def test_claim_evidence_paths_must_not_escape_the_candidate(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    outside = tmp_path.parent / "outside-evidence.txt"
    outside.write_text("not candidate evidence", encoding="utf-8")
    path = tmp_path / "release" / "claims.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["claims"][0]["evidence"] = ["../outside-evidence.txt"]
    path.write_text(json.dumps(document), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("dataset.split_summary.evidence invalid" in error for error in errors)


def test_claim_evidence_must_be_publication_allowlisted(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "release" / "claims.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["claims"][0]["evidence"] = ["release/publication-allowlist.json"]
    path.write_text(json.dumps(document), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("dataset.split_summary.evidence not allowlisted" in error for error in errors)


def test_known_claim_status_cannot_be_upgraded_without_policy_change(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "release" / "claims.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["claims"][0]["status"] = "verified-static"
    path.write_text(json.dumps(document), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("dataset.split_summary.status" in error and "historical-unreproduced" in error for error in errors)


@pytest.mark.parametrize("field", ["limitations", "publication_wording"])
def test_claim_caveats_are_required(tmp_path: Path, field: str) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "release" / "claims.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["claims"][0][field] = ""
    path.write_text(json.dumps(document), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any(f"dataset.split_summary.{field}" in error for error in errors)


def test_required_claim_cannot_be_deleted(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "release" / "claims.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["claims"] = [claim for claim in document["claims"] if claim["id"] != "linkage.hf_model_to_reports"]
    path.write_text(json.dumps(document), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("linkage.hf_model_to_reports: missing required claim" in error for error in errors)


@pytest.mark.parametrize(
    ("old", "new", "expected_error"),
    [
        ("0.5869", "0.9999", "README missing calibrated baseline metrics"),
        (
            "not current-version performance guarantees",
            "current-version performance guarantees",
            "README missing release disclaimer",
        ),
    ],
)
def test_readme_claims_and_disclaimers_are_calibrated(
    tmp_path: Path, old: str, new: str, expected_error: str
) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "README.md"
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any(expected_error in error for error in errors), errors


def test_repository_spdx_identifier_is_enforced(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "pyproject.toml"
    text = path.read_text(encoding="utf-8").replace(
        'license = "AGPL-3.0-only"', 'license = "MIT"'
    )
    path.write_text(text, encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("repository license SPDX" in error for error in errors), errors


def test_repository_requires_the_official_complete_agpl_v3_text(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    (tmp_path / "LICENSE").write_text(
        "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3, 19 November 2007\n",
        encoding="utf-8",
    )

    errors = verify_repository_claims(tmp_path)

    assert any("official AGPL-3.0 license text" in error for error in errors), errors


def test_publication_allowlist_must_not_retain_mit_relicensing_language(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    path = tmp_path / "release" / "publication-allowlist.json"
    policy = json.loads(path.read_text(encoding="utf-8"))
    policy["files"][0]["license_basis"] = "project-authored; MIT repository license"
    path.write_text(json.dumps(policy), encoding="utf-8")

    errors = verify_repository_claims(tmp_path)

    assert any("allowlist still references MIT" in error for error in errors), errors
