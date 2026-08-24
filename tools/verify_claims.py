"""Cross-check structured release claims against committed static evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tomllib
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any

from app.model_artifact import HF_MODEL_FILE, HF_MODEL_REVISION, HF_MODEL_SHA256

ALLOWED_STATUSES = {
    "verified-static",
    "verified-external-metadata",
    "historical-unreproduced",
    "blocked",
    "excluded",
}

AGPL_V3_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"

EXPECTED_CLAIM_STATUSES = {
    "dataset.split_summary": "historical-unreproduced",
    "metrics.baseline_eval": "historical-unreproduced",
    "metrics.baseline_per_class": "historical-unreproduced",
    "benchmark.onnx_latency": "historical-unreproduced",
    "training.baseline_log": "verified-static",
    "metrics.weighted_eval": "historical-unreproduced",
    "metrics.weighted_per_class": "historical-unreproduced",
    "training.weighted_log": "verified-static",
    "hf.model_revision": "verified-external-metadata",
    "linkage.hf_model_to_reports": "blocked",
    "split.historical_membership": "blocked",
    "converter.synthetic_contracts": "verified-static",
    "redistribution.image_artifacts": "excluded",
    "license.repository": "verified-static",
    "license.ultralytics_model": "verified-external-metadata",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_eval_report(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    overall_match = re.search(
        r"Overall — mask mAP50: ([0-9.]+), mask mAP50-95: ([0-9.]+)\*\* "
        r"\(box mAP50: ([0-9.]+), box mAP50-95: ([0-9.]+)\)",
        text,
    )
    if overall_match is None:
        raise ValueError(f"cannot parse overall metrics from {path.as_posix()}")
    classes: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.startswith("| defect_"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 9:
            raise ValueError(f"cannot parse class row from {path.as_posix()}: {line}")
        classes[cells[0]] = {
            "val_images": int(cells[1]),
            "val_instances": int(cells[2]),
            "mask_map50": cells[5],
            "mask_map50_95": cells[6],
        }
    return {
        "overall": {
            "mask_map50": overall_match.group(1),
            "mask_map50_95": overall_match.group(2),
            "box_map50": overall_match.group(3),
            "box_map50_95": overall_match.group(4),
        },
        "classes": classes,
    }


def _parse_dataset_stats(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    seed_match = re.search(r"- seed: (\d+)", text)
    kept_match = re.search(r"- kept: (\d+) train / (\d+) val images", text)
    if seed_match is None or kept_match is None:
        raise ValueError(f"cannot parse split summary from {path.as_posix()}")
    classes: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        if not line.startswith("| defect_"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 7:
            raise ValueError(f"cannot parse dataset class row from {path.as_posix()}: {line}")
        classes[cells[0]] = {"val_images": int(cells[2]), "val_instances": int(cells[4])}
    return {
        "summary": {
            "seed": int(seed_match.group(1)),
            "train_images": int(kept_match.group(1)),
            "val_images": int(kept_match.group(2)),
        },
        "classes": classes,
    }


def _parse_benchmark(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    protocol_match = re.search(r"imgsz=(\d+), batch=(\d+), warmup=(\d+), iters=(\d+)", text)
    if protocol_match is None:
        raise ValueError(f"cannot parse benchmark protocol from {path.as_posix()}")
    devices: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        if line.startswith("| GPU ("):
            device = "gpu"
        elif line.startswith("| CPU ("):
            device = "cpu"
        else:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        devices[device] = {"mean_ms": cells[1], "p50_ms": cells[2], "p95_ms": cells[3]}
    return {
        "imgsz": int(protocol_match.group(1)),
        "batch": int(protocol_match.group(2)),
        "warmup": int(protocol_match.group(3)),
        "iters": int(protocol_match.group(4)),
        **devices,
    }


def _parse_training_log(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "metrics/mAP50-95(M)" not in rows[0]:
        raise ValueError(f"cannot parse mask training metrics from {path.as_posix()}")
    best = max(rows, key=lambda row: Decimal(row["metrics/mAP50-95(M)"]))
    return {
        "rows": len(rows),
        "max_mask_map50_95_epoch": int(best["epoch"]),
        "max_mask_map50_95": best["metrics/mAP50-95(M)"],
    }


def _compare(errors: list[str], claim_id: str, expected: Any, actual: Any, field: str = "") -> None:
    prefix = f"{claim_id}.{field}" if field else claim_id
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            errors.append(f"{prefix}: expected object, found {type(actual).__name__}")
            return
        for key, expected_value in expected.items():
            if key not in actual:
                errors.append(f"{prefix}.{key}: missing from static evidence")
            else:
                _compare(errors, claim_id, expected_value, actual[key], f"{field}.{key}".strip("."))
    elif expected != actual:
        errors.append(f"{prefix}: claim={expected!r}, evidence={actual!r}")


def _claim_map(claims_document: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    claims: dict[str, dict[str, Any]] = {}
    for claim in claims_document.get("claims", []):
        claim_id = claim.get("id")
        if not isinstance(claim_id, str) or not claim_id:
            errors.append("claims.json: every claim requires a non-empty id")
            continue
        if claim_id in claims:
            errors.append(f"claims.json: duplicate claim id {claim_id}")
            continue
        if claim.get("status") not in ALLOWED_STATUSES:
            errors.append(f"{claim_id}.status: unsupported status {claim.get('status')!r}")
        expected_status = EXPECTED_CLAIM_STATUSES.get(claim_id)
        if expected_status is not None and claim.get("status") != expected_status:
            errors.append(
                f"{claim_id}.status: expected {expected_status!r}, found {claim.get('status')!r}"
            )
        for field in ("limitations", "publication_wording"):
            value = claim.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{claim_id}.{field}: non-empty text is required")
        wording = claim.get("publication_wording", "")
        if claim.get("status") == "historical-unreproduced" and "historical" not in wording.lower():
            errors.append(f"{claim_id}.publication_wording: historical caveat is required")
        if claim.get("status") == "blocked" and "not" not in wording.lower():
            errors.append(f"{claim_id}.publication_wording: blocked claim must prohibit publication")
        if claim.get("status") == "excluded" and "not included" not in wording.lower():
            errors.append(f"{claim_id}.publication_wording: exclusion must say not included")
        claims[claim_id] = claim
    for claim_id in EXPECTED_CLAIM_STATUSES.keys() - claims.keys():
        errors.append(f"{claim_id}: missing required claim")
    return claims, errors


def _publication_allowlisted_paths(root: Path) -> set[str]:
    policy = _read_json(root / "release" / "publication-allowlist.json")
    return {
        entry["path"]
        for entry in policy.get("files", [])
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }


def _repository_license_values(root: Path) -> dict[str, str]:
    license_bytes = (root / "LICENSE").read_bytes().replace(b"\r\n", b"\n")
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        "spdx": project.get("project", {}).get("license"),
        "license_sha256": hashlib.sha256(license_bytes).hexdigest(),
    }


def _evidence_path(root: Path, value: Any) -> tuple[str, Path] | None:
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or value != relative.as_posix():
        return None
    candidate = (root / Path(*relative.parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return value, candidate


def _verify_readme(root: Path, claims: dict[str, dict[str, Any]]) -> list[str]:
    text = (root / "README.md").read_text(encoding="utf-8")
    lower = text.lower()
    required_disclaimers = (
        "historical, unreproduced",
        "not current-version performance guarantees",
        "artifact-to-report linkage is **blocked**",
        "source-only publication",
        "no-go",
    )
    errors = []
    for phrase in required_disclaimers:
        if phrase not in lower:
            errors.append(f"README missing release disclaimer: {phrase!r}")

    calibrated_groups = {
        "baseline metrics": [
            claims["metrics.baseline_eval"]["value"]["mask_map50"],
            claims["metrics.baseline_eval"]["value"]["mask_map50_95"],
        ],
        "weighted metrics": [
            claims["metrics.weighted_eval"]["value"]["mask_map50"],
            claims["metrics.weighted_eval"]["value"]["mask_map50_95"],
        ],
        "GPU benchmark": [
            claims["benchmark.onnx_latency"]["value"]["gpu"]["mean_ms"],
            claims["benchmark.onnx_latency"]["value"]["gpu"]["p95_ms"],
        ],
        "CPU benchmark": [
            claims["benchmark.onnx_latency"]["value"]["cpu"]["mean_ms"],
            claims["benchmark.onnx_latency"]["value"]["cpu"]["p95_ms"],
        ],
    }
    for label, values in calibrated_groups.items():
        if any(str(value) not in text for value in values):
            errors.append(f"README missing calibrated {label}")
    return errors


def _hf_values(evidence: dict[str, Any]) -> dict[str, Any]:
    files = {entry["path"]: entry for entry in evidence.get("files", [])}
    onnx = files.get("steel_defect_yolo26s_seg_best.onnx", {})
    pt = files.get("steel_defect_yolo26s_seg_best.pt", {})
    return {
        "main_revision": evidence.get("main_revision"),
        "onnx_lfs_sha256": onnx.get("lfs_sha256"),
        "onnx_size": onnx.get("size"),
        "pt_lfs_sha256": pt.get("lfs_sha256"),
        "pt_size": pt.get("size"),
    }


def verify_repository_claims(root: Path) -> list[str]:
    """Return static-evidence mismatches without running models or datasets."""
    root = root.resolve()
    claims_document = _read_json(root / "release" / "claims.json")
    claims, errors = _claim_map(claims_document)
    allowlisted_paths = _publication_allowlisted_paths(root)
    license_values = _repository_license_values(root)
    if license_values["spdx"] != "AGPL-3.0-only":
        errors.append(
            "repository license SPDX: expected 'AGPL-3.0-only', "
            f"found {license_values['spdx']!r}"
        )
    if license_values["license_sha256"] != AGPL_V3_SHA256:
        errors.append(
            "LICENSE must contain the official AGPL-3.0 license text: "
            f"expected SHA-256 {AGPL_V3_SHA256}, found {license_values['license_sha256']}"
        )
    publication_policy = _read_json(root / "release" / "publication-allowlist.json")
    for entry in publication_policy.get("files", []):
        if not isinstance(entry, dict):
            continue
        license_basis = entry.get("license_basis")
        if isinstance(license_basis, str) and re.search(r"\bMIT\b", license_basis, re.IGNORECASE):
            errors.append(f"publication allowlist still references MIT: {entry.get('path')!r}")
    for claim_id, claim in claims.items():
        evidence = claim.get("evidence", [])
        if not isinstance(evidence, list):
            errors.append(f"{claim_id}.evidence: expected a list")
            continue
        for evidence_value in evidence:
            validated = _evidence_path(root, evidence_value)
            if validated is None:
                errors.append(f"{claim_id}.evidence invalid: {evidence_value!r}")
                continue
            evidence_path, absolute_path = validated
            if not absolute_path.is_file():
                errors.append(f"{claim_id}.evidence missing: {evidence_path}")
            elif evidence_path not in allowlisted_paths:
                errors.append(f"{claim_id}.evidence not allowlisted: {evidence_path}")

    baseline_eval = _parse_eval_report(root / "reports" / "eval_results.md")
    dataset = _parse_dataset_stats(root / "reports" / "dataset_stats.md")
    benchmark = _parse_benchmark(root / "reports" / "benchmark.md")
    training = _parse_training_log(root / "reports" / "training_results.csv")
    hf_values = _hf_values(_read_json(root / "release" / "huggingface-evidence.json"))
    actual_by_claim = {
        "dataset.split_summary": dataset["summary"],
        "metrics.baseline_eval": baseline_eval["overall"],
        "metrics.baseline_per_class": baseline_eval["classes"],
        "benchmark.onnx_latency": benchmark,
        "training.baseline_log": training,
        "hf.model_revision": hf_values,
        "license.repository": license_values,
    }

    weighted_report = root / "reports" / "defect1_weighted" / "eval_results.md"
    weighted_log = root / "reports" / "defect1_weighted" / "training_results.csv"
    if weighted_report.exists():
        weighted_eval = _parse_eval_report(weighted_report)
        actual_by_claim["metrics.weighted_eval"] = weighted_eval["overall"]
        actual_by_claim["metrics.weighted_per_class"] = weighted_eval["classes"]
    if weighted_log.exists():
        actual_by_claim["training.weighted_log"] = _parse_training_log(weighted_log)

    for claim_id, actual in actual_by_claim.items():
        claim = claims.get(claim_id)
        if claim is None:
            if claim_id.startswith("metrics.weighted") or claim_id == "training.weighted_log":
                continue
            errors.append(f"{claim_id}: missing structured claim")
            continue
        _compare(errors, claim_id, claim.get("value"), actual)

    for class_name, eval_counts in baseline_eval["classes"].items():
        dataset_counts = dataset["classes"].get(class_name)
        if dataset_counts is None:
            errors.append(f"{class_name}: missing from dataset_stats.md")
            continue
        for field in ("val_images", "val_instances"):
            if eval_counts[field] != dataset_counts[field]:
                errors.append(
                    f"{class_name}.{field}: eval_results={eval_counts[field]!r}, "
                    f"dataset_stats={dataset_counts[field]!r}"
                )
    if HF_MODEL_FILE != "steel_defect_yolo26s_seg_best.onnx":
        errors.append(f"app.model_artifact.filename: unexpected pinned filename {HF_MODEL_FILE!r}")
    if HF_MODEL_REVISION != hf_values["main_revision"]:
        errors.append(
            f"app.model_artifact.revision: app={HF_MODEL_REVISION!r}, evidence={hf_values['main_revision']!r}"
        )
    if HF_MODEL_SHA256 != hf_values["onnx_lfs_sha256"]:
        errors.append(
            f"app.model_artifact.onnx_lfs_sha256: app={HF_MODEL_SHA256!r}, "
            f"evidence={hf_values['onnx_lfs_sha256']!r}"
        )
    errors.extend(_verify_readme(root, claims))
    return sorted(errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    errors = verify_repository_claims(args.root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print("Static claim evidence is internally consistent.")


if __name__ == "__main__":
    main()
