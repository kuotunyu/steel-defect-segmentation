# License and redistribution review

Audit date: 2026-08-24

This is a conservative engineering release review, not legal advice.

## Verdict by asset class

| Asset class | Candidate treatment | Engineering verdict |
|---|---|---|
| Original repository code and prose | Retained under the existing MIT notice | Conditional GO for filtered source publication, assuming the publisher has the rights represented by the existing notice |
| Candidate audit code and documents | Added to the MIT-licensed source tree | GO with the same source-only condition |
| Third-party Python packages | Referenced by dependency metadata; not vendored | Package licenses apply separately; dependency listing is not a license grant |
| Ultralytics code/architecture/runtime | Referenced/imported; not installed by CPU-only audit | AGPL-3.0 or an applicable Enterprise license is required under Ultralytics' published position |
| Fine-tuned `.pt` and ONNX artifacts | Not included; optional immutable HF reference only | NO-GO for republication or closed-source/commercial deployment without separate rights review |
| Severstal images and annotations | Not included | NO-GO for redistribution from this candidate |
| Sanity/prediction images and demo GIF | Not included | NO-GO because they contain original competition image pixels and no auditable redistribution grant was established |
| PNG training/comparison charts | Not included under the binary-clean policy | Excluded conservatively; numeric CSV/Markdown evidence remains |
| Aggregate Markdown/CSV reports | Retained and labeled historical/unreproduced | Conditional GO as non-image project-authored evidence; does not grant dataset/model rights |

## Ultralytics boundary

The visible Hugging Face model card is tagged `agpl-3.0`. Ultralytics' current
[license page](https://www.ultralytics.com/license) says its code, architectures,
training pipelines, and trained/fine-tuned models require either AGPL-3.0
compliance or an applicable Enterprise license. It also describes proprietary,
private, SaaS, embedded, and commercial use as Enterprise-license cases.

The candidate's `LICENSE` remains the source repository's existing MIT notice;
no Ultralytics source or model bytes are vendored. MIT licensing of the
project-authored files does not override obligations that arise when combining
or running them with Ultralytics software/models. A publisher should present
that distinction adjacent to every runtime/model instruction.

## Severstal/Kaggle boundary

Kaggle's official
[competition data page](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data)
labels the data license “Subject to Competition Rules.” The
[rules page](https://www.kaggle.com/competitions/severstal-steel-defect-detection/rules)
did not expose a stable, auditable redistribution grant during this review.
Kaggle's [Terms](https://www.kaggle.com/terms) also require users to respect
content ownership and competition-specific rules.

Consequently the candidate does not infer permission from prior public use,
small sample size, transformation, overlay, filename, or hash. Every source
JPG, prediction/sanity overlay, and demo GIF is excluded. Exact paths and
rationales are in `release/source-exclusions.json`.

## Hashes are not authorization

`release/manifest.json` hashes candidate bytes for integrity. HF LFS hashes
identify externally hosted artifact metadata. Neither kind of hash proves
copyright ownership, dataset-rule compliance, model/report provenance, or
permission to redistribute.

## Publication decision

- **Conditional GO:** filtered source candidate only, after a human confirms
  contributor/copyright authority and accepts the disclosed third-party terms.
- **NO-GO:** competition data or image derivatives, model/ONNX republication,
  hosted inference/Space deployment, closed-source integration, commercial
  performance promises, or a claim that HF artifacts produced the committed
  reports without additional rights and provenance evidence.
