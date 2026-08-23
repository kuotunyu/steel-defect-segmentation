# CPU-only clean-public candidate implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a fresh-history, CPU-only, allowlist-enforced public source candidate linked to source commit `8fb6566998d3aacaf240ba63ad58bbc3b0dded49`, while excluding data/model/image artifacts and stopping before publication.

**Architecture:** Keep the existing converter as the tested production boundary, add small pure-Python evidence and release-audit tools, and express publication decisions in structured JSON. A fresh Git repository contains only reviewed files; a manifest/export gate proves the candidate and a clean export have the same allowed contents.

**Tech Stack:** Python 3.11+, NumPy, OpenCV headless, Pytest, Ruff, JSON/CSV/Hashlib from the standard library, uv, GitHub Actions.

## Global Constraints

- Do not train, evaluate, infer, export ONNX, or use a GPU.
- Do not download the Severstal dataset or any model artifact.
- Do not recompute model results.
- Do not create a GitHub repository, remote, push, tag, Release, Hugging Face Space, or other external publication.
- Do not modify or clean the source repository or touch another CV repository.
- Candidate commits must use `kuotunyu <61350295+kuotunyu@users.noreply.github.com>`.
- If available physical memory drops below 6 GiB, run only pure-Python tests and audit commands.
- Hashes identify content and integrity only; they never establish redistribution authorization.
- Historical GPU/model claims must not be represented as current-version guarantees.

---

## File map

- `scripts/convert_severstal_to_yolo.py`: strict converter contracts and future split-manifest emission.
- `tests/test_convert_severstal_to_yolo.py`: hand-derived adversarial RLE/component/polygon/split cases.
- `tools/verify_claims.py`: parse committed reports and check only static cross-file consistency.
- `tests/test_verify_claims.py`: controlled fixtures plus candidate-report integration checks.
- `tools/release_audit.py`: allowlist, manifest, binary/privacy/notebook, and structured-evidence gates.
- `tools/build_public_export.py`: fail-closed clean export from the publication allowlist.
- `app/model_artifact.py`: immutable HF artifact coordinates and checksum guard without importing model runtimes.
- `tests/test_release_audit.py`: mutation-oriented tests for every release gate and export refusal.
- `tests/test_model_artifact.py`: fake-downloader tests for revision pinning and checksum refusal.
- `release/publication-allowlist.json`: exact publishable path list with category and license basis.
- `release/manifest.json`: size/SHA-256 integrity inventory for every allowlisted file except itself.
- `release/claims.json`: public claim status, exact evidence, limitations, and publication wording.
- `release/source-provenance.json`: source SHA/status/remote fact without a personal absolute path.
- `release/huggingface-evidence.json`: immutable HF revision and LFS metadata observed without download.
- `release/source-exclusions.json`: source paths/categories excluded for rights/privacy reasons.
- `release/LICENSE_REVIEW.md`: code/dependency/model/dataset licensing verdict.
- `release/PRIVACY_REVIEW.md`: secret, path, notebook-output, and artifact privacy verdict.
- `release/PUBLICATION_CHECKLIST.md`: stop-before-publication checklist and final GO/NO-GO split.
- `README.md`: calibrated historical claims and publication boundaries.
- `.github/workflows/ci.yml`: dev-only, CPU-only lint/test/audit pipeline.
- `pyproject.toml` and `uv.lock`: CPU test dependencies, including OpenCV headless.

### Task 1: Establish a filtered baseline and CPU-only environment

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Modify: `notebooks/steel_defect_yolo26_train.ipynb`
- Commit: all imported allowlisted source files

**Interfaces:**
- Consumes: fresh Git repository with the design commit and no remote.
- Produces: output-free notebook and a dev environment containing `numpy`, `opencv-python-headless`, `nbformat`, `pytest`, and `ruff`, but not Torch/Ultralytics/ONNX Runtime.

- [ ] **Step 1: Record candidate and source baselines**

Run read-only commands in both repositories:

```powershell
git status --porcelain=v2 --branch
git rev-parse HEAD
git remote -v
```

Expected candidate: design commit on `main`, no remote. Expected source: clean
`main` at `8fb6566998d3aacaf240ba63ad58bbc3b0dded49` with only the existing
`practice` remote.

- [ ] **Step 2: Add CPU test dependency and candidate build ignores**

Add `opencv-python-headless>=4.10` to the dev group and add `public-export/`
plus `release-audit-output/` to `.gitignore`. Keep model/runtime dependencies
out of the dev-only install path.

- [ ] **Step 3: Clear notebook outputs mechanically**

Use `nbformat` to set every cell's `execution_count` to `None` and every code
cell's `outputs` to `[]`. Parse it again and assert zero output items and zero
non-null execution counts. Do not execute any cell.

- [ ] **Step 4: Lock and install the dev-only environment**

Run:

```powershell
uv lock
uv sync --locked --only-group dev
uv run --only-group dev python -c "import cv2, numpy, pytest; print(cv2.__version__)"
uv run --only-group dev python -c "import importlib.util; assert importlib.util.find_spec('torch') is None; assert importlib.util.find_spec('ultralytics') is None; assert importlib.util.find_spec('onnxruntime') is None"
```

- [ ] **Step 5: Run the imported baseline tests and lint**

Run `uv run --only-group dev pytest -q` and
`uv run --only-group dev ruff check .`. Record any pre-existing failure before
changing behavior.

- [ ] **Step 6: Commit the filtered baseline**

Run `git diff --check`, verify the staged tree contains no `.jpg`, `.png`,
`.gif`, `.pt`, `.onnx`, dataset, `runs/`, or `weights/` path, then commit with
`chore: import filtered source baseline`.

### Task 2: Harden RLE decoding with adversarial TDD

**Files:**
- Modify: `tests/test_convert_severstal_to_yolo.py`
- Modify: `scripts/convert_severstal_to_yolo.py`

**Interfaces:**
- Consumes: `rle_decode(rle: str, height: int, width: int) -> numpy.ndarray`.
- Produces: the same signature, now rejecting invalid dimensions, odd token
  counts, non-integers, non-positive starts/lengths, unsorted or
  overlapping runs, and runs beyond `height * width`.

- [ ] **Step 1: Write literal boundary and column-major tests**

Add a table proving `"1 1 3 1 6 1"` on a 2x3 image yields
`[[1, 1, 0], [0, 0, 1]]`, plus runs ending exactly at the final pixel and an
all-pixel run. A blank RLE must decode to an all-zero mask so it remains the
inverse of empty-mask encoding. Expected masks must be literal NumPy arrays.

- [ ] **Step 2: Run the new valid-input tests**

Run their exact Pytest node IDs. They may pass as characterization tests; keep
them because changing reshape order or the 1-index adjustment must break them.

- [ ] **Step 3: Write malformed-input tests and verify RED**

Parameterize these inputs and required `ValueError` reasons:

```python
cases = [
    ("1", "start/length pairs"),
    ("one 2", "integers"),
    ("0 1", "positive"),
    ("1 0", "positive"),
    ("7 1", "exceeds mask size"),
    ("3 2 2 1", "strictly ordered"),
    ("1 3 3 1", "overlap"),
]
```

Also reject zero/negative dimensions. Run and confirm failures are caused by
missing validation, not test setup.

- [ ] **Step 4: Implement minimal strict validation**

Parse tokens with Python `int`, validate pairs before allocating a mask, require
strictly increasing non-overlapping 1-indexed runs, and then fill/reshape in
Fortran order. Do not canonicalize malformed RLE silently.

- [ ] **Step 5: Verify GREEN and commit**

Run the converter test file and all tests, then commit
`fix: validate column-major RLE inputs`.

### Task 3: Audit connected components and polygon conversion with TDD

**Files:**
- Modify: `tests/test_convert_severstal_to_yolo.py`
- Modify: `scripts/convert_severstal_to_yolo.py`

**Interfaces:**
- Consumes: `mask_to_instances(mask, min_area)`,
  `instance_to_polygon(inst_mask)`, and
  `polygon_to_label_line(class_id, polygon)`.
- Produces: validated 2-D binary-mask behavior, explicit 8-connectivity,
  deterministic largest outer contour behavior, documented lossy hole handling,
  and finite in-range YOLO coordinates for class IDs 1 through 4.

- [ ] **Step 1: Write component tests and verify RED where validation is absent**

Use literal 5x5 masks to prove diagonal pixels belong to one 8-connected
component, orthogonally separated islands produce two components, fragments
below `min_area` are counted/dropped, and a donut is counted as one instance
with one hole-bearing-instance count. Reject non-2-D/non-binary masks and
`min_area < 1`.

- [ ] **Step 2: Implement minimal mask validation and verify GREEN**

Normalize boolean/0-1 masks to contiguous `uint8`, reject all other values, and
keep `connectivity=8` explicit. Run the new nodes and the full converter tests.

- [ ] **Step 3: Write polygon behavior tests**

Prove a 3x3 filled rectangle yields an outer contour with at least three points;
a single-pixel component is degenerate (`None`); a donut contour does not encode
its hole; and a disconnected input selects the contour with the largest area.
The hole test documents known YOLO single-polygon lossiness rather than claiming
pixel-perfect conversion.

- [ ] **Step 4: Write label validation tests and verify RED**

Reject class IDs `0` and `5`, polygons with shape other than `(N, 2)`, fewer
than three points, or NaN/Inf. Preserve the literal normalization expectation
for 1600x256 and the Severstal-to-YOLO `1..4 -> 0..3` mapping.

- [ ] **Step 5: Implement minimal geometry validation, verify, and commit**

Run converter tests and all tests, then commit
`fix: define component and polygon contracts`.

### Task 4: Enforce split and leakage invariants with TDD

**Files:**
- Modify: `tests/test_convert_severstal_to_yolo.py`
- Modify: `scripts/convert_severstal_to_yolo.py`

**Interfaces:**
- Produces: `validate_split_invariants(strata: dict[str, list[str]], train_ids: set[str], val_ids: set[str]) -> None` and `write_split_manifest(path: Path, *, seed: int, val_frac: float, strata: dict[str, list[str]], train_ids: set[str], val_ids: set[str]) -> None`.
- Consumes: sets returned by `stratified_split`.

- [ ] **Step 1: Write duplicate/leakage tests and verify RED**

Tests must reject an ID repeated within one stratum, an ID appearing in two
strata, train/validation overlap, missing IDs, unexpected IDs, blank IDs, and a
`val_frac` outside `(0, 1)`. Keep determinism and rare-stratum representation
tests with exact literal sets/counts.

- [ ] **Step 2: Implement validator and invoke it from splitting**

Validate input membership before shuffling and output membership immediately
after construction. Raise `ValueError` with the offending IDs sorted in the
message.

- [ ] **Step 3: Write split-manifest test and verify RED**

Write to `tmp_path` and assert exact JSON fields: schema version, seed,
validation fraction, sorted train/validation IDs, per-stratum counts, and a
SHA-256 digest over canonical JSON of the two ID lists. Label the digest as
integrity-only in the schema.

- [ ] **Step 4: Implement future-run manifest emission**

The converter writes `split_manifest.json` inside `out_dir` after validating
the split. It must not copy that manifest into this release candidate because
no historical dataset run is being performed.

- [ ] **Step 5: Verify and commit**

Run converter tests and all tests, then commit
`feat: enforce split leakage invariants`.

### Task 5: Verify committed claims without model execution

**Files:**
- Create: `tools/__init__.py`
- Create: `tools/verify_claims.py`
- Create: `tests/test_verify_claims.py`
- Create: `release/claims.json`
- Create: `release/source-provenance.json`
- Create: `release/huggingface-evidence.json`

**Interfaces:**
- Produces: `verify_repository_claims(root: Path) -> list[str]`; an empty list
  means static consistency, while each string is a precise mismatch.
- Consumes: committed Markdown/CSV plus structured release evidence only.

- [ ] **Step 1: Write controlled claim-verifier tests and verify RED**

Fixtures must catch a changed overall mask mAP, a changed class metric, a
benchmark mean/p95 mismatch, a validation-count mismatch, and an HF LFS size or
OID that is not the immutable observed value. A fixture with the exact expected
values returns no errors.

- [ ] **Step 2: Implement focused parsers**

Use `csv`, `json`, `re`, and `decimal.Decimal`. Parse exact source report fields,
compare README-rounded values with declared tolerances, verify per-class
validation image/instance counts against `dataset_stats.md`, and check benchmark
protocol values (`imgsz=1024`, batch 1, warmup 10, iterations 100). Do not import
model/runtime packages.

- [ ] **Step 3: Add structured evidence**

Record source SHA `8fb6566998d3aacaf240ba63ad58bbc3b0dded49`, clean source status,
the prohibited remote as provenance-only, HF main revision
`992bcbfbe53013eb0e3efbaba3356d6eb52f7152`, immutable artifact OIDs/sizes,
observation date, and source URLs. Do not record the local absolute source path.

- [ ] **Step 4: Add claim statuses**

Represent dataset/split facts, mask metrics, ONNX latency, model identity,
converter guarantees, and licensing claims. Mark report values
`historical-unreproduced`; mark the HF tree metadata
`verified-external-metadata`; mark model-to-report identity and actual historical
split non-overlap `blocked`; mark converter synthetic behavior
`verified-static` after tests.

- [ ] **Step 5: Run integration verification and commit**

Run `python -m tools.verify_claims --root .`, its tests, all tests, and Ruff.
Commit `audit: link historical claims to static evidence`.

### Task 6: Build fail-closed publication audit and clean export with TDD

**Files:**
- Create: `tools/release_audit.py`
- Create: `tools/build_public_export.py`
- Create: `tests/test_release_audit.py`
- Create: `release/publication-allowlist.json`
- Create: `release/manifest.json`
- Create: `release/source-exclusions.json`

**Interfaces:**
- Produces: `audit_release(root: Path) -> list[str]`,
  `build_manifest(root: Path, policy: dict) -> dict`, and
  `build_public_export(root: Path, destination: Path) -> None`.
- Consumes: exact-path allowlist policy and structured evidence from Task 5.

- [ ] **Step 1: Write allowlist/forbidden-artifact tests and verify RED**

Temporary repositories must fail for an unallowlisted file, a missing
allowlisted file, model/archive/dataset/binary-image suffixes, paths under
`weights/`, `runs/`, `data/`, `datasets/`, and Git LFS pointer content. A clean
literal text tree passes the path gate.

- [ ] **Step 2: Write privacy/notebook tests and verify RED**

Fail on private-key headers, GitHub/HF/AWS token prefixes, Windows or Unix
user-profile absolute paths, notebook outputs, and non-null execution counts. Do not flag
credential environment-variable names such as `KAGGLE_API_TOKEN` when no value
is embedded.

- [ ] **Step 3: Write manifest tests and verify RED**

Assert SHA-256, byte size, category, and non-empty `license_basis` for every
allowlisted file except `release/manifest.json`. Mutating one byte must produce
one path-specific drift error. Assert the manifest declares hashes as
`integrity_only` and `not_authorization`.

- [ ] **Step 4: Implement audit and manifest generation**

Walk without following symlinks, ignore only `.git`, `.venv`, `__pycache__`,
Pytest/Ruff caches, and configured build destinations, and fail on symlinks.
Use exact normalized POSIX relative paths. Provide `check` and
`update-manifest` CLI subcommands.

- [ ] **Step 5: Write export tests and verify RED**

The builder must copy exactly allowlisted files, preserve bytes, audit the
destination, reject an existing destination even when empty, and reject source
manifest drift before copying.

- [ ] **Step 6: Implement export builder and candidate policy**

Populate the policy only after all intended source, report, documentation,
test, workflow, and release files are known. List all source image/chart/GIF
paths in `source-exclusions.json` by relative path and exclusion category;
source Git blob IDs may be included as identity evidence with an explicit
`not_authorization` field.

- [ ] **Step 7: Verify and commit**

Update the manifest, run audit/export tests, build one disposable clean export,
audit it, then remove only that exact verified disposable directory. Commit
`feat: enforce clean publication allowlist`.

### Task 7: Calibrate public documentation, licensing, privacy, and CI

**Files:**
- Modify: `README.md`
- Create: `release/LICENSE_REVIEW.md`
- Create: `release/PRIVACY_REVIEW.md`
- Create: `release/PUBLICATION_CHECKLIST.md`
- Modify: `.github/workflows/ci.yml`
- Modify: `app/app.py`
- Create: `app/model_artifact.py`
- Create: `tests/test_model_artifact.py`

**Interfaces:**
- Consumes: structured claim/evidence statuses and release audit commands.
- Produces: publication wording that never upgrades unreproduced historical
  results, plus CPU-only CI and revision-pinned optional model retrieval.

- [ ] **Step 1: Calibrate README claims**

Lead with candidate scope. Present metrics and latency in a “historical source
reports, not rerun for this candidate” section. Remove all links/embeds for
excluded images. State that actual historical split IDs and model-to-report
identity cannot be independently verified from committed evidence. Remove
inline-manufacturing deployment guarantees and distinguish CPU-friendly format
from measured/current CPU performance.

- [ ] **Step 2: Write pinned-artifact tests and verify RED**

With a fake downloader, assert
`resolve_pinned_artifact(local_path, downloader, repo_id, filename, revision, expected_sha256)`
passes `revision=992bcbfbe53013eb0e3efbaba3356d6eb52f7152`, verifies downloaded
bytes before returning, rejects a SHA-256 mismatch, and leaves an explicitly
provided existing local path untouched. No test may import Gradio, Ultralytics,
Hugging Face Hub, or access the network.

- [ ] **Step 3: Pin optional HF retrieval metadata without downloading**

Change the app's default HF download call to pass revision
`992bcbfbe53013eb0e3efbaba3356d6eb52f7152`, document the expected ONNX LFS
SHA-256, and use the tested standard-library checksum guard before model
loading. Keep the Hugging Face import inside the download-only branch. Do not
run the app or retrieve the artifact.

- [ ] **Step 4: Write release verdict documents**

State: MIT for original candidate code; AGPL-3.0/Enterprise obligations for
Ultralytics code/models; no dataset/model/image binaries in candidate; Kaggle
data license remains “subject to competition rules”; image-bearing derivatives
blocked; hashes not authorization; source-code-only publication is conditional
GO, model/Space/weight/image publication is NO-GO without separate rights and
evidence review.

- [ ] **Step 5: Make CI explicitly CPU-only**

Set `CUDA_VISIBLE_DEVICES: ""`, install only the locked dev group, run Ruff,
Pytest, `python -m tools.verify_claims --root .`,
`python -m tools.release_audit check --root .`, and a temporary clean-export
build/audit. Do not install the project/runtime dependency set.

- [ ] **Step 6: Update manifest, verify, and commit**

Run Ruff, tests, both audit CLIs, notebook parse, and clean export. Commit
`docs: calibrate public release claims`.

### Task 8: Fresh completion verification and checkpoint

**Files:**
- Update: `release/manifest.json` if final file bytes changed
- Update: `release/PUBLICATION_CHECKLIST.md` with exact observed results

**Interfaces:**
- Produces: a clean `PUBLIC_CANDIDATE_READY` commit with no remote and a final
  evidence bundle; performs no external publication action.

- [ ] **Step 1: Recheck memory and select the allowed verification tier**

If free physical memory is at least 6 GiB, run the full CPU suite. Otherwise run
only pure-Python claim/release audit tests and record the reduced tier as a
checkpoint blocker.

- [ ] **Step 2: Run the complete fresh verification matrix**

```powershell
uv sync --locked --only-group dev
uv run --only-group dev ruff check .
uv run --only-group dev pytest -q
uv run --only-group dev python -m tools.verify_claims --root .
uv run --only-group dev python -m tools.release_audit check --root .
```

Build a new disposable export and repeat claim verification and release audit
inside it. Parse the notebook and assert zero outputs/execution counts. Confirm
Torch, Ultralytics, and ONNX Runtime remain absent from the dev environment.

- [ ] **Step 3: Verify Git and publication safety**

Confirm the candidate has no remote/tag, all commits have the required
author/committer, no tracked or exported forbidden artifact exists, and no
process performed a push. Confirm `git diff --check`, `git status --short`, and
manifest drift are clean.

- [ ] **Step 4: Verify the source repository is unchanged**

Re-run source HEAD/status/remote checks and compare them byte-for-byte with the
recorded baseline facts. Do not run a cleanup command in source.

- [ ] **Step 5: Create the checkpoint commit**

After fresh checks, stage only candidate governance/evidence updates and commit
with message `chore: mark PUBLIC_CANDIDATE_READY`. Do not tag it.

- [ ] **Step 6: Report handoff facts**

Report absolute candidate path, checkpoint SHA, command/test counts, license
verdict, excluded categories/paths, source-integrity result, and separate GO or
NO-GO decisions for filtered source code versus model/data/image/Space release.
