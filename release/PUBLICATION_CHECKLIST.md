# External publication stop checklist

Checkpoint target: `PUBLIC_CANDIDATE_READY`

No item in this document authorizes an external action. This candidate must
stop before repository creation, remote addition, push, tag, Release, or Space
deployment.

## Candidate gates

- [x] Fresh Git history; source Git objects/history not inherited.
- [x] Prohibited legacy remote not present in candidate.
- [x] Candidate commit identity configured to the requested no-reply identity.
- [x] Source images, overlays, demo GIF, binary charts, data, weights, and runs
  excluded from the candidate.
- [x] Notebook outputs and execution counts cleared.
- [x] RLE, component, polygon, and split contracts covered by synthetic CPU
  tests.
- [x] Historical metrics and benchmark values classified as unreproduced.
- [x] HF revision and LFS metadata captured without artifact download.
- [x] HF-to-Git-to-report linkage classified as blocked.
- [x] Publication allowlist, integrity manifest, privacy review, license review,
  and clean-export gate present.
- [x] Final fresh test/lint/claim/audit/export evidence recorded in this file.
- [x] Final source HEAD/status recheck recorded in this file.
- [x] The commit containing this checklist is the untagged
  `PUBLIC_CANDIDATE_READY` checkpoint.

## Final verification evidence

Recorded on 2026-08-24 before creating the checkpoint commit:

- Memory tier: full CPU verification allowed; 31.69 GiB total visible memory
  and 12.65 GiB free before the clean install, above the 6 GiB threshold.
- Clean install: a new CPython 3.14.5 environment installed 19 locked dev-only
  packages. Torch, Ultralytics, and ONNX Runtime were absent.
- Tests: `118 passed` with Pytest 9.1.1 in the clean environment, including
  adversarial tests added after an independent release-candidate review.
- Lint: Ruff 0.15.21 reported `All checks passed!`.
- Static claims: `tools.verify_claims` reported internal consistency.
- Independent review: no critical finding; claim status/caveat enforcement,
  evidence-path containment/allowlisting, sensitive-text patterns, nested
  forbidden directories, model suffixes, adjacent RLE runs, and polygon bounds
  were hardened and covered by regression tests.
- Publication audit: allowlist, privacy, notebook, and manifest checks passed.
- Notebook: zero outputs and zero non-null execution counts across 15 cells.
- Candidate inventory: 44 allowlisted files, with 43 files in the SHA-256
  manifest; `release/manifest.json` is the declared non-recursive self-exclusion.
- Git safety before checkpoint: nine candidate commits, all with the requested
  author/committer identity; zero remotes, zero tags, zero forbidden artifact
  paths in reachable history, and a clean worktree.
- Exclusion evidence: all 42 source tracked paths omitted by the filtered import
  match `release/source-exclusions.json`; 41 are JPG/PNG/GIF artifacts and no
  exclusion hash is presented as authorization.
- Source integrity: source `main` remained clean at
  `8fb6566998d3aacaf240ba63ad58bbc3b0dded49`; its existing `practice` remote
  remained unchanged and was never pushed.
- Clean export: an allowlist-only 44-file export passed both static-claim and
  publication audits. Generated audit exports remain gitignored local evidence
  and are not candidate content.

## Human decisions required after the checkpoint

1. Confirm authority to publish all MIT-noticed project-authored files and the
   chosen repository-level licensing presentation.
2. Accept the documented Ultralytics AGPL-3.0/Enterprise boundary for any
   runtime, model, or deployment use.
3. Obtain legal/owner confirmation before publishing any Severstal image,
   image-bearing derivative, dataset content, model binary, or hosted inference
   experience.
4. Decide whether to update the HF model card with the eventual public Git
   commit and stronger model/report evidence. That update is not part of this
   candidate.
5. Only then create a new public repository/remote and publish the filtered
   source. Never push this work to the legacy remote recorded in provenance.

## Engineering GO/NO-GO

| Publication scope | Decision at candidate stage |
|---|---|
| This exact filtered source tree | Conditional GO after final gates and human license acceptance |
| Source binary images/overlays/demo/charts | NO-GO |
| Severstal data/annotations | NO-GO |
| Model/ONNX republication or Space deployment | NO-GO pending separate rights and provenance review |
| Claim that HF artifacts produced committed metrics/latency | NO-GO; linkage evidence absent |
| Closed-source/commercial performance guarantee | NO-GO |
