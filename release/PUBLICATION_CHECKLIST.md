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
- [ ] Final fresh test/lint/claim/audit/export evidence recorded in this file.
- [ ] Final source HEAD/status recheck recorded in this file.
- [ ] `PUBLIC_CANDIDATE_READY` commit created with a clean worktree.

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
