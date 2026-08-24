# Steel Surface Defect Instance Segmentation

This project explores instance segmentation for elongated, sparse, and sometimes
fragmented defects on steel surfaces. It converts Severstal run-length encoded
annotations into instance masks and YOLO segmentation polygons, then connects
that dataset path to a YOLO26 training notebook, evaluation scripts, ONNX export
and benchmarking utilities, and a Gradio demonstration app.

The repository is a reproducible code and evidence portfolio—not a claim of a
production-ready industrial inspection system. Competition data, model weights,
ONNX files, and image-bearing results are deliberately not included.

## Pipeline

```mermaid
flowchart LR
    A[Column-major RLE] --> B[Strict run validation]
    B --> C[Binary class masks]
    C --> D[8-connected components]
    D --> E[Outer-contour polygons]
    E --> F[YOLO segmentation labels]
    F --> G[YOLO26 train and evaluate]
    G --> H[ONNX export and benchmark]
    H --> I[Gradio demo]
```

The converter treats annotation geometry as a contract:

1. Decode one-indexed RLE in Fortran/column-major order.
2. Reject malformed, unordered, overlapping, adjacent, or out-of-bounds runs.
3. Validate non-empty two-dimensional binary masks before OpenCV calls.
4. Split masks with explicit 8-connectivity and minimum-area filtering.
5. Emit normalized YOLO polygons only when their coordinates are inside the
   1600×256 image boundary.

YOLO's single-polygon label format cannot preserve holes. The converter records
hole-bearing components, but their outer contours fill holes when rasterized.
That is an intentional, documented lossy boundary.

## Repository tour

- [`scripts/convert_severstal_to_yolo.py`](scripts/convert_severstal_to_yolo.py)
  implements conversion, synthetic split guards, and future split manifests.
- [`notebooks/steel_defect_yolo26_train.ipynb`](notebooks/steel_defect_yolo26_train.ipynb)
  captures the historical YOLO26 training workflow with all outputs cleared.
- [`scripts/evaluate.py`](scripts/evaluate.py) and
  [`scripts/export_benchmark.py`](scripts/export_benchmark.py) retain the
  evaluation and ONNX workflow as source.
- [`app/`](app/) contains the demonstration app, revision-pinned external
  model reference handling, and segmentation statistics.
- [`tests/`](tests/) contains CPU-only synthetic and adversarial tests for
  conversion, leakage invariants, evidence, artifact pinning, and publication
  hygiene.

## Synthetic verification and split integrity

The CPU-only test path covers literal column-major examples, malformed RLE,
connected-component edge cases, degenerate polygons, hole loss, coordinate
bounds, deterministic splits, duplicate IDs, train/validation overlap,
membership drift, external artifact checksum behavior, and fail-closed public
exports.

Future conversion runs write a `split_manifest.json` containing sorted train
and validation ImageIds plus an integrity-only membership digest. The historical
reported 6,598/734 split predates that feature and has no committed membership
manifest. Its actual non-overlap and content-level deduplication therefore
remain **blocked** from independent verification.

## Historical results

These values come from committed Markdown/CSV summaries and pass static
cross-file consistency checks. They are **historical, unreproduced
observations**, not current-version performance guarantees.

| Historical source report | Recorded protocol | Recorded result |
|---|---|---:|
| Baseline mask evaluation | reported 734-image validation split, seed 42, `imgsz=1024` | mask mAP50 **0.5869**; mask mAP50-95 **0.2324** |
| Weighted-run mask evaluation | same reported split and image size | mask mAP50 **0.5599**; mask mAP50-95 **0.2156** |
| ONNX GPU latency | RTX 4090, batch 1, warmup 10, 100 iterations | mean **8.04 ms**; p95 **8.46 ms** |
| ONNX CPU latency | CPU model not recorded; same batch/warmup/iterations | mean **167.39 ms**; p95 **179.35 ms** |

See [baseline evaluation](reports/eval_results.md),
[weighted evaluation](reports/defect1_weighted/eval_results.md), and the
[historical benchmark](reports/benchmark.md). No training, evaluation,
inference, export, or benchmark was rerun while preparing this public candidate.
The benchmark lacks raw samples, exact CPU identity, environment lock, and an
immutable model-to-report link.

The baseline CSV has 99 epoch rows and a largest logged mask mAP50-95 of
0.24294 at epoch 92. The weighted CSV has 60 rows and a largest logged value of
0.22067 at epoch 45. These are CSV facts, not proof of checkpoint identity.

## Hugging Face reference boundary

The optional external model repository is referenced at immutable revision
`992bcbfbe53013eb0e3efbaba3356d6eb52f7152`. Its visible LFS object identities
and sizes are recorded in
[`release/huggingface-evidence.json`](release/huggingface-evidence.json);
no model file is included here.

The model card does not identify the source Git SHA, historical split
membership, training run, or captured evaluation/benchmark environment.
Therefore the HF artifact-to-report linkage is **blocked**. Filename and rounded
number similarity are not provenance. Optional retrieval code pins the revision
and verifies the recorded ONNX SHA-256, but that download/runtime path was not
exercised by the CPU-only release audit.

## CPU-only development checks

Install only the locked development group:

```bash
uv sync --locked --only-group dev
uv run --only-group dev ruff check .
uv run --only-group dev pytest -q
uv run --only-group dev python -m tools.verify_claims --root .
uv run --only-group dev python -m tools.release_audit check --root .
```

This group uses NumPy, OpenCV-headless, nbformat, Pytest, and Ruff. It does not
install Torch, Ultralytics, ONNX Runtime, CUDA, datasets, or model weights.

Build an allowlist-only copy into a path that does not already exist:

```bash
uv run --only-group dev python -m tools.build_public_export ./public-export
```

The builder copies exact allowlisted paths, verifies the integrity manifest, and
fails closed on unreviewed files, binary/model artifacts, secrets, personal
paths, Git LFS pointers, and notebook outputs.

## Public-source candidate boundary

This is an AGPL-aligned, CPU-audited public source candidate. Release governance
is intentionally kept after the project overview; the machine-readable details
are in the [claim matrix](release/claims.json), [license review](release/LICENSE_REVIEW.md),
[privacy review](release/PRIVACY_REVIEW.md), [publication allowlist](release/publication-allowlist.json),
and [publication checklist](release/PUBLICATION_CHECKLIST.md).

Included are owner-approved project-authored code, tests, the output-free
notebook, prose, and aggregate reports. Excluded are Severstal annotations and
images, sanity/prediction images, demo GIFs, binary charts, datasets, runs,
weights, ONNX files, and hosted inference. Hashes identify bytes for integrity;
they never establish redistribution permission.

Source-only publication of the exact allowlisted tree is **GO** for repository
closure. The following remain **NO-GO** without separate rights and evidence:

- competition data, annotations, source images, or image-bearing derivatives;
- model/ONNX republication or hosted inference;
- claims that the HF artifacts produced the committed metrics or benchmark; and
- closed-source or private commercial deployment that does not satisfy
  applicable AGPL source-availability obligations.

## License

Owner-approved retained project-authored material in this repository is
licensed **GNU AGPL v3 only (AGPL-3.0-only)**; see [LICENSE](LICENSE). Third-party
Python packages, Ultralytics software/models, Kaggle competition assets, and
external Hugging Face artifacts retain their own licenses and terms and are not
relicensed by this repository.

Closed-source or private commercial deployment requires a separately applicable
license when AGPL obligations will not be met—for example, an appropriate
Ultralytics Enterprise license where Ultralytics software or models are used.
Review the [license boundary](release/LICENSE_REVIEW.md) before deployment. This
repository is not legal advice.
