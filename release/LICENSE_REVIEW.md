# License and redistribution review

Audit date: 2026-08-24

This is a conservative engineering release review, not legal advice.

## Owner decision recorded for this candidate

The owner confirmed authority to publish the retained project-authored code,
tests, output-free notebook, prose, and aggregate reports. The owner selected
**AGPL-3.0-only** for that retained repository content. The root [LICENSE](../LICENSE)
is the complete, verbatim GNU Affero General Public License version 3 text, and
`pyproject.toml` records the same SPDX identifier.

That decision does not relicense third-party packages, Ultralytics software or
models, Kaggle competition assets, or external Hugging Face artifacts.

## Verdict by asset class

| Asset class | Candidate treatment | Engineering verdict |
|---|---|---|
| Owner-approved project code, tests, notebook, and prose | Retained under AGPL-3.0-only | GO in the exact allowlisted source tree |
| Project-authored aggregate Markdown/CSV reports | Retained, AGPL-3.0-only, and labeled historical/unreproduced | GO as non-image evidence; does not grant underlying dataset/model rights |
| Third-party Python packages | Referenced by dependency metadata; not vendored | Their own licenses apply; this repository does not relicense them |
| Ultralytics code/architecture/runtime | Referenced/imported; not installed by the CPU-only audit | Use must satisfy applicable AGPL-3.0 obligations or a separately applicable license |
| Fine-tuned `.pt` and ONNX artifacts | Not included; immutable HF metadata reference only | NO-GO for republication or provenance claims from this candidate |
| Severstal images and annotations | Not included | NO-GO for redistribution |
| Sanity/prediction images and demo GIF | Not included | NO-GO; they contain competition image pixels and no auditable redistribution grant was established |
| PNG training/comparison charts | Excluded under the binary-clean policy | Numeric CSV/Markdown evidence remains |
| Hosted inference/Space | Not created | NO-GO pending separate model, data, licensing, and provenance review |

## Repository AGPL boundary

The repository license applies to owner-approved retained project-authored
material. GNU AGPL v3 includes source-availability obligations for modified
versions used through network interaction. Anyone distributing, modifying, or
operating the covered work must assess and satisfy the license terms.

A closed-source or private commercial deployment that will not satisfy
applicable AGPL source-availability obligations requires a separately applicable
license. When Ultralytics software or models are used, that may mean an
appropriate Ultralytics Enterprise license. Commercial use is not automatically
forbidden by this repository; the deployment must use a licensing path that
actually covers its architecture and distribution/network-use model.

Dependency names in `pyproject.toml`, `uv.lock`, or `app/requirements.txt`
are metadata only. They do not make dependency packages AGPL-3.0-only, and they
do not grant model or dataset rights.

## Ultralytics and external-model boundary

The visible Hugging Face model card is tagged `agpl-3.0`. Ultralytics'
[license page](https://www.ultralytics.com/license) describes AGPL-3.0 and
Enterprise licensing paths for its software and models.

No Ultralytics source or model bytes are vendored in this candidate. The HF
repository is recorded only as an immutable external reference. Its current
artifact metadata is not cryptographically linked to the committed evaluation
or benchmark reports, so the candidate must not state or imply that those
artifacts produced the reported metrics.

## Severstal/Kaggle boundary

Kaggle's official
[competition data page](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data)
labels the data license “Subject to Competition Rules.” The
[rules page](https://www.kaggle.com/competitions/severstal-steel-defect-detection/rules)
did not expose a stable, auditable redistribution grant during this review.
Kaggle's [Terms](https://www.kaggle.com/terms) also require respect for content
ownership and competition-specific rules.

The candidate does not infer permission from prior public use, sample size,
transformation, overlay, filename, or hash. Source images, annotations,
prediction/sanity overlays, demo images, datasets, weights, ONNX files, and runs
remain excluded. Exact imported-source exclusions are recorded in
`release/source-exclusions.json`.

## Hashes are not authorization

`release/manifest.json` hashes candidate bytes for integrity. HF LFS hashes
identify externally hosted artifact metadata. Neither proves copyright
ownership, competition-rule compliance, model/report provenance, or permission
to redistribute.

## Publication decision

- **GO:** source-only GitHub publication closure for the exact allowlisted,
  AGPL-3.0-only candidate.
- **NO-GO:** competition assets or derivatives, model/ONNX republication,
  hosted inference, unsupported HF-to-report provenance claims, or a
  closed-source/private commercial deployment without a separately applicable
  licensing basis when AGPL obligations will not be met.
