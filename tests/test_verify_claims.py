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
            },
            {
                "id": "training.baseline_log",
                "status": "verified-static",
                "value": {"rows": 2, "max_mask_map50_95_epoch": 2, "max_mask_map50_95": "0.25"},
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
            },
        ],
    }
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
