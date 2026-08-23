# Privacy and sensitive-content review

Audit date: 2026-08-24

## Actions taken

- Built a fresh-history candidate rather than carrying the source Git object
  database or prohibited remote.
- Imported only reviewed tracked paths; ignored local weights, runs, dist files,
  personal notes, caches, and agent configuration were never copied.
- Cleared all outputs and execution counts from the 15-cell notebook without
  executing it.
- Excluded 41 tracked binary image/chart files from the source snapshot.
- Stored the source repository identity and SHA without storing its local
  absolute filesystem path.
- Performed no model/dataset download and no inference, so no new prediction or
  input-image artifact was created.

## Machine-enforced checks

`tools/release_audit.py` fails on:

- any file outside the exact publication allowlist;
- dataset/model/archive/binary-image paths or Git LFS pointers;
- notebook outputs or non-null execution counts;
- common private-key, GitHub token, Hugging Face token, and AWS key signatures;
- Windows user-profile and Unix home-directory absolute paths;
- symlinks, non-text files without an approved type, or manifest drift.

Credential variable names used as instructions, such as `KAGGLE_API_TOKEN`,
are allowed only when no credential value is embedded. Synthetic tests mutate
each gate to prove it fails.

## Findings

No credential value, private key, personal absolute path, notebook output,
model binary, dataset archive, or image artifact is allowlisted. Public account
names, source URLs, contributor identity, and the project contact/commit email
are intentional project provenance rather than hidden personal-path leakage.

The historical weighted-run YAML contains generic Colab paths under `/content`;
it does not identify a local user profile or contain a credential. It is kept
as static run metadata.

## Residual boundary

The scanner is a defense-in-depth pattern check, not a proof that arbitrary text
contains no sensitive meaning. Human review remains required before external
publication. The clean export must be generated from the allowlist and audited
again; copying files manually is outside the reviewed workflow.
