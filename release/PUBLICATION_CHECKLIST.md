# External publication stop checklist

Checkpoint target: `AGPL_ALIGNED_PUBLIC_CANDIDATE_READY`

No item in this document authorizes an external action. This candidate stops
before repository creation, remote addition, push, pull request, tag, Release,
or Space deployment.

## Owner decisions applied

- [x] Owner confirmed publication authority for retained project-authored code,
  tests, output-free notebook, prose, and aggregate reports.
- [x] Owner selected AGPL-3.0-only for that retained repository content.
- [x] Third-party dependencies and external artifacts remain under their own
  licenses and are not represented as relicensed by this repository.
- [x] Severstal data/assets, image-bearing derivatives, model/ONNX files, runs,
  and hosted inference remain NO-GO.
- [x] HF artifacts remain immutable external references only; model-to-report
  provenance remains blocked.

## Candidate gates

- [x] Fresh isolated Git history; source Git objects/history not inherited.
- [x] Prohibited legacy remote absent; candidate has zero remotes and zero tags.
- [x] Candidate commits use the requested no-reply author/committer identity.
- [x] Root `LICENSE` is the complete official GNU AGPL v3 text and
  `pyproject.toml` declares SPDX `AGPL-3.0-only`.
- [x] Source images, annotations, overlays, demo GIF, binary charts, datasets,
  weights, ONNX files, and runs are excluded.
- [x] Internal `docs/superpowers` design and implementation planning files are
  removed from the final public working tree and publication allowlist.
- [x] Notebook outputs and execution counts are cleared.
- [x] RLE, component, polygon, license, claim, and split contracts are covered
  by synthetic CPU tests.
- [x] Historical metrics and benchmark values remain classified as
  historical-unreproduced.
- [x] Historical split provenance and HF artifact-to-report linkage remain
  classified as blocked.
- [x] Publication allowlist, integrity manifest, privacy review, license review,
  and clean-export gate are synchronized.
- [x] The commit containing this checklist is the untagged
  `AGPL_ALIGNED_PUBLIC_CANDIDATE_READY` checkpoint.

## Final bounded-polish verification evidence

Recorded on 2026-08-24 before creating the final checkpoint commit:

- License text: 661-line official GNU AGPL v3 text; normalized SHA-256
  `0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0`.
- License metadata: `pyproject.toml` and the structured claim matrix both use
  `AGPL-3.0-only`; publication policy contains no MIT relicensing language.
- Tests: `122 passed` in the isolated CPU-only development environment.
- Lint: Ruff reported `All checks passed!`.
- Static claims: `tools.verify_claims` reported internal consistency.
- Publication audit: allowlist, sensitive-text, personal-path, notebook,
  forbidden-artifact, license, and manifest checks passed.
- Candidate inventory: 42 exact allowlisted files and 41 integrity-manifest
  entries; `release/manifest.json` is the declared non-recursive self-exclusion.
- Notebook: zero outputs and zero non-null execution counts across 15 cells.
- Imported-source exclusions: all 42 omitted source-tracked paths remain
  recorded; 41 are JPG/PNG/GIF artifacts, hashes are not presented as
  authorization, and no excluded bytes are in the public tree.
- Git hygiene: reachable history contains no dataset/image/model/ONNX/archive,
  credential-like content, or personal absolute path; candidate has no remote
  or tag.
- Source integrity: the old source repository remains clean at
  `8fb6566998d3aacaf240ba63ad58bbc3b0dded49`; its existing remote is unchanged
  and was never pushed.
- Clean export: an exact 42-file allowlist-only export passed static-claim and
  publication audits. Generated verification output is gitignored and is not
  candidate content.

## Remaining honest blockers

1. Historical train/validation ImageId membership was never committed, so the
   reported split cannot be independently leakage-audited.
2. HF model metadata is not cryptographically linked to the committed
   evaluation or benchmark reports.
3. Competition data/assets, image-bearing derivatives, model binaries, and
   hosted inference still require separate rights and provenance decisions.
4. Closed-source or private commercial deployment that will not meet applicable
   AGPL obligations requires a separately applicable license, such as an
   appropriate Ultralytics Enterprise license where relevant.

## Engineering GO/NO-GO

| Publication scope | Decision |
|---|---|
| Exact 42-file AGPL-3.0-only source allowlist | GO for source-only GitHub publication closure |
| Source binary images/overlays/demo/charts | NO-GO |
| Severstal data/annotations | NO-GO |
| Model/ONNX republication or hosted inference | NO-GO |
| Claim that HF artifacts produced committed metrics/latency | NO-GO; linkage evidence absent |
| Claim that historical metrics are currently reproduced | NO-GO |
| Closed-source/private commercial deployment without an applicable licensing basis | NO-GO |

Terminal condition after the final clean commit:
`AGPL_ALIGNED_PUBLIC_CANDIDATE_READY`.
