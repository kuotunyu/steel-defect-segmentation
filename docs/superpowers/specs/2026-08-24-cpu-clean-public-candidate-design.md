# CPU-only clean-public candidate design

## Decision and authority

The repository owner asked for an autonomous, CPU-only public release candidate
and explicitly authorized professional judgment while unavailable. This design
therefore records the selected approach and its conservative assumptions instead
of waiting for interactive approval. No external publication is part of this
work.

The selected approach is a new allowlist-only Git repository. It imports only
reviewed files from source commit
`8fb6566998d3aacaf240ba63ad58bbc3b0dded49`; it does not inherit the source Git
object database, commit history, configured `practice` remote, ignored weights,
or ignored local files. Provenance is carried as explicit evidence, not as
publishable history containing files that later commits merely delete.

## Scope and hard constraints

The candidate will audit and harden the Severstal RLE-to-YOLO converter, validate
algorithmic split invariants, cross-check committed numeric reports, establish a
Git/Hugging Face evidence link, and add machine-enforced release governance.

The audit will not train or evaluate a model, perform inference, export ONNX,
use a GPU, download a model, or download the Severstal dataset. It will not
create or mutate any GitHub/Hugging Face publication target. It will not modify
the source repository. The available physical memory was 11.88 GiB at the
start, above the 6 GiB restriction; nevertheless all candidate verification is
CPU-only.

## Candidate boundaries

### Executable code boundary

The converter remains the production unit for RLE decoding, 8-connected
component extraction, contour conversion, and deterministic stratified
splitting. It will reject malformed/non-canonical RLE and invalid geometry
instead of relying on NumPy slice behavior. It will expose an explicit split
invariant validator and emit train/validation IDs on future conversions so a
future run can prove image-level non-overlap without publishing image content.

Synthetic tests will cover column-major addressing, image-boundary runs,
overlapping/unsorted/out-of-bounds runs, diagonal connectivity, single-pixel
degeneracy, holes, disconnected masks, coordinate normalization, invalid class
IDs, duplicate split membership, determinism, and rare strata. The tests use
hand-derived masks and never access competition data.

### Evidence boundary

Committed `reports/*.md` and numeric CSV files are historical evidence only.
The audit may parse and compare those files, but it will not invoke Ultralytics,
ONNX Runtime, model checkpoints, or dataset files. A claim matrix will classify
each claim as one of:

- `verified-static`: internally consistent with committed text/CSV evidence;
- `verified-external-metadata`: confirmed from an external repository page
  without downloading artifacts;
- `historical-unreproduced`: plausible committed output not rerun here;
- `blocked`: missing the linkage needed for public assertion; or
- `excluded`: deliberately absent from the public candidate.

Metric and latency values will never be described as current-version guarantees.
They may be presented only as historical observations from the source reports,
with the original hardware/protocol and evidence limitations adjacent to the
numbers.

### Redistribution boundary

The public candidate excludes all Severstal source images, prediction overlays,
sanity overlays, demo GIFs, and every binary chart/image from the source. This
is intentionally stricter than trying to distinguish whether a particular
render contains enough original pixels to be restricted. A blob hash may
identify an excluded source artifact for traceability, but a hash is never
accepted as a license or authorization basis.

Numeric aggregate reports and code are retained with explicit origin and
license caveats. The notebook may be retained only after every output and
execution count is cleared and a privacy scan finds no credential value.
Model weights and ONNX files are link-only external artifacts and are never
part of this candidate or its export.

### Licensing boundary

Original repository code remains under its existing MIT notice. Ultralytics is
not vendored; using its package, architecture, or fine-tuned model is separately
subject to AGPL-3.0 or an applicable Enterprise license. The currently visible
Hugging Face model card declares AGPL-3.0. Kaggle labels the Severstal data
license as subject to competition rules, and the public rules page did not
provide an auditable redistribution grant in this review. Accordingly:

- publishing this filtered source candidate is separable from redistributing
  the dataset or model binaries;
- competition images and image-bearing derivatives are publication-blocked;
- weights, ONNX, hosted inference, and closed-source/commercial integration are
  outside the candidate and require a separate rights decision.

This is an engineering release verdict, not legal advice.

## External evidence snapshot

On 2026-08-24, the visible Hugging Face `main` revision was
`992bcbfbe53013eb0e3efbaba3356d6eb52f7152`. Its tree listed four commits and
three release files plus `.gitattributes`: `README.md`, a 42,055,906-byte ONNX
artifact, and a 23,329,949-byte PyTorch artifact. The artifact-add commit
`035e0638d712450d8cff2416a2dab2ec3368ed49` displayed LFS SHA-256 identifiers
`6571dd111fb331d27b2c844312c328d348172df9b5029cf2a554a6ea56b9ae19`
(ONNX) and
`b58dd904b9760f2c493bb37d2897deabd7035111495cc45eb414ab8d4e04f914`
(`.pt`). The current tree attributed both binaries to that add commit.

This proves repository metadata identity, not that either binary matches the
local historical reports. The Hugging Face card contains no source Git SHA,
training-run ID, immutable dataset split manifest, evaluation command capture,
or benchmark environment lock. The model-to-metrics linkage is therefore
blocked until separate evidence is supplied; the candidate will not fabricate
it.

## Release governance architecture

The candidate will contain:

- a structured claim matrix and source/Hugging Face provenance records;
- a publication allowlist and a generated SHA-256/size manifest;
- license, privacy, redistribution, and publication verdict documents;
- a pure-Python release auditor that rejects unallowlisted files, model/data
  artifacts, notebook outputs, secret-like content, absolute personal paths,
  and manifest drift;
- a clean-export builder that copies only allowlisted, manifested files to a
  new empty directory and refuses to overwrite existing content;
- CPU-only CI that installs only the development dependency group and runs
  Ruff, Pytest, and release audit checks with GPU visibility disabled.

The manifest is an integrity inventory only. Each entry carries a content
category and license basis; the manifest itself is excluded from its own hash
set to avoid recursion and is validated structurally.

## Error handling and safe failure

Every release gate fails closed with a non-zero exit and paths/reasons suitable
for remediation. Missing evidence downgrades a claim; it does not get inferred
from filename similarity, rounded values, or hashes. A clean export refuses a
pre-existing output directory. The candidate has no remote, so accidental push
cannot target the prohibited legacy repository.

## Acceptance criteria

The `PUBLIC_CANDIDATE_READY` checkpoint may be created only after fresh evidence
shows all of the following:

1. Ruff, all Pytest tests, the standalone release audit, and notebook parse
   checks pass using CPU-only development dependencies.
2. Synthetic converter tests demonstrate the intended RLE, connectivity,
   contour, polygon, and split behavior, including expected lossy hole handling.
3. Static report checks agree on committed values; historical values remain
   labeled unreproduced and are not promoted to guarantees.
4. No dataset/model/archive/binary image artifact, notebook output, credential,
   or personal absolute path is tracked or present in a clean export.
5. The clean export exactly matches the allowlist and manifest and itself passes
   the standalone audit.
6. The candidate has no Git remote; every candidate commit author/committer is
   `kuotunyu <61350295+kuotunyu@users.noreply.github.com>`.
7. The source repository still reports its original clean status and HEAD
   `8fb6566998d3aacaf240ba63ad58bbc3b0dded49`.
8. No tag, release, repository, push, Space, training, inference, model download,
   or dataset download occurred.

The final verdict will distinguish source-code publication readiness from the
separately blocked publication or deployment of dataset-derived imagery and
model artifacts.
