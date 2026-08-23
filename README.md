# Steel Defect Segmentation — CPU-only public source candidate

This tree is a clean-public **source-code release candidate** for a YOLO26
instance-segmentation project trained historically on the Kaggle Severstal:
Steel Defect Detection competition data. It intentionally stops before any
external publication.

The candidate was prepared without training, evaluation, inference, ONNX
export, GPU use, model download, or dataset download. Its current guarantees
are limited to CPU-only synthetic converter tests, static evidence consistency,
and publication-boundary checks. See the machine-readable
[claim matrix](release/claims.json) and the
[publication checklist](release/PUBLICATION_CHECKLIST.md).

## What is and is not included

Included:

- RLE-to-YOLO segmentation conversion code and adversarial synthetic tests;
- output-free training notebook and reproduction scripts;
- committed historical aggregate Markdown/CSV reports;
- claim, provenance, license, privacy, allowlist, and integrity evidence; and
- CPU-only dev dependencies, Ruff, Pytest, and clean-export tooling.

Excluded:

- Severstal source images and annotations;
- sanity images, prediction overlays, the demo GIF, and all binary charts;
- `.pt`, `.onnx`, TensorRT, archive, dataset, and training-run artifacts; and
- the source repository's Git objects, remote configuration, and stale internal
  plan.

The exact source exclusions are recorded in
[release/source-exclusions.json](release/source-exclusions.json). Hashes in
this project are integrity/identity evidence only; they are never treated as
redistribution authorization.

## Converter contracts verified with synthetic data

`scripts/convert_severstal_to_yolo.py` now enforces:

- one-indexed, column-major (Fortran-order) RLE;
- positive, ordered, non-overlapping runs that remain inside the mask;
- 8-connected component extraction with explicit minimum-area filtering;
- one largest outer contour per component; and
- deterministic, duplicate-free train/validation ImageId membership.

YOLO's single polygon does not represent holes. A hole-bearing component is
counted, but its outer-contour label fills the hole when rasterized. This is a
documented lossy boundary, not a pixel-perfect conversion claim.

Future converter runs emit `split_manifest.json` next to the converted dataset,
including sorted train/validation IDs and an integrity-only membership digest.
The historical 6,598/734 split predates this feature and has no committed ID
manifest, so its actual non-overlap and content-level deduplication cannot be
independently verified from this repository.

## Historical reports — not rerun for this candidate

The following values are transcribed from committed source reports and pass
cross-file/static consistency checks. They are **historical, unreproduced
observations**, not current-version performance guarantees.

| Historical source report | Protocol | Recorded result |
|---|---|---:|
| Baseline mask evaluation | 734-image reported validation split, seed 42, `imgsz=1024` | mask mAP50 **0.5869**; mask mAP50-95 **0.2324** |
| Weighted-run mask evaluation | same reported split and image size | mask mAP50 **0.5599**; mask mAP50-95 **0.2156** |
| ONNX GPU latency | RTX 4090, batch 1, warmup 10, 100 iterations | mean **8.04 ms**; p95 **8.46 ms** |
| ONNX CPU latency | source report does not identify the CPU model; same batch/warmup/iterations | mean **167.39 ms**; p95 **179.35 ms** |

Full committed tables are in [reports/eval_results.md](reports/eval_results.md),
[reports/defect1_weighted/eval_results.md](reports/defect1_weighted/eval_results.md),
and [reports/benchmark.md](reports/benchmark.md). Only summary statistics were
committed for the benchmark; raw timings, package versions, CPU identity, and
an immutable model-to-report link are absent.

The baseline training CSV contains 99 epoch rows; its largest logged mask
mAP50-95 value is 0.24294 at epoch 92. The weighted CSV contains 60 rows; its
largest logged mask mAP50-95 value is 0.22067 at epoch 45. These CSV facts do
not prove which checkpoint Ultralytics selected or which artifact produced the
separate evaluation report.

## Hugging Face evidence boundary

The optional external model repository was observed at immutable revision
`992bcbfbe53013eb0e3efbaba3356d6eb52f7152` without downloading its files. The
candidate records the visible LFS SHA-256 and size metadata in
[release/huggingface-evidence.json](release/huggingface-evidence.json).

The model card does not identify source Git SHA
`8fb6566998d3aacaf240ba63ad58bbc3b0dded49`, a training-run ID, the historical
split membership, or an evaluation/benchmark capture. Therefore the current HF
artifact-to-report linkage is **blocked**, even though the filenames and rounded
numbers are consistent. Optional app retrieval is revision-pinned and verifies
the recorded ONNX SHA-256 before loading; the audit did not exercise that path.

## CPU-only audit and clean export

Install only the locked development group:

```bash
uv sync --locked --only-group dev
uv run --only-group dev ruff check .
uv run --only-group dev pytest -q
uv run --only-group dev python -m tools.verify_claims --root .
uv run --only-group dev python -m tools.release_audit check --root .
```

This path installs NumPy, OpenCV-headless, nbformat, Pytest, and Ruff. It does
not install Torch, Ultralytics, ONNX Runtime, CUDA, or model weights.

To build a clean copy in a path that does not already exist:

```bash
uv run --only-group dev python -m tools.build_public_export ./public-export
```

The builder refuses an existing destination, copies exact allowlisted paths,
and audits the exported bytes against `release/manifest.json`.

## Reproduction boundary

Reproducing conversion or historical experiments requires separately accepting
the Kaggle competition rules and downloading the dataset directly from Kaggle.
No data credential belongs in this repository. Model training/evaluation and
the legacy GPU/CPU benchmark scripts are outside the CPU-only candidate audit
and were not executed.

The demo code is retained as source, but running it installs separately licensed
runtime dependencies and may download the revision-pinned external model. Do
not treat its presence as evidence of a deployed Space, a current benchmark, or
fitness for production quality control.

## License and release verdict

Original repository code retains its existing MIT notice in [LICENSE](LICENSE).
Ultralytics code, architecture, and trained/fine-tuned models are separately
subject to AGPL-3.0 or an applicable Ultralytics Enterprise license. The HF
model card is tagged AGPL-3.0. Severstal data remains subject to Kaggle
competition rules; no image redistribution permission was established here.

The engineering verdict is:

- **Conditional GO:** publish only this filtered source candidate after a human
  accepts the documented third-party license conditions and final checklist.
- **NO-GO:** publish dataset/image derivatives, republish model binaries, claim
  HF-to-report provenance, deploy a Space, or make closed-source/commercial
  promises without separate rights and evidence review.

See [release/LICENSE_REVIEW.md](release/LICENSE_REVIEW.md) for the detailed
boundary. This repository is not legal advice.
