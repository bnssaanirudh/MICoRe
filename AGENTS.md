# Working rules

These rules apply to everyone who changes this repository: both team members and any coding assistant either of us uses.

## Before you start

- Read [project.md](project.md) for scope, [tasklist.md](tasklist.md) for what is in progress, and [decisions.md](decisions.md) for what has already been decided. Do not reopen a logged decision without adding a new entry that supersedes it.

## Keep progress visible

- Each piece of work that changes the repository also updates `tasklist.md`: set the status, and fill in the commit or result when the task is done.
- Any choice that affects the method, data, evaluation, scope or deliverables gets an entry in `decisions.md`: ID, date, decision, reason, alternatives rejected.
- Commit and push these two files together with the work they describe.

## Research integrity

- `history/` is read-only. Never edit, regenerate or overwrite anything in it.
- Freeze `docs/protocol.md` (endpoints, splits, comparators, selection rules, seeds) and record its hash in `decisions.md` before tuning anything (done: tag `protocol-v1`, D-024). Later changes need a new decision and a dated amendment at the bottom of the protocol.
- Do not load, inspect or tune on held-out recordings or held-out disagreement pairs before the primary comparison. Leakage tests in `tests/` must pass.
- Every number quoted in the proposal, report or paper must trace back to a file in `results/` or a cited primary source.
- Keep negative results. If a gate fails, narrow the claim; do not change the endpoint.
- Paper evidence comes only from published datasets (Chambers, LiU-ICE, Tennessee Eastman, or other published reference benchmarks). Synthetic data are internal checks only (D-042).
- A dataset added after results are seen needs a protocol amendment committed before any of its signal values are read, and is reported separately (as Amendment 10).
- Raw data goes in `data/raw/`, which is git-ignored. Record the source URL, size and SHA-256 of every file in `data/manifests/`.
- Every experiment script calls `micore_fuse.provenance.provenance(...)`, which verifies the raw files against their manifests and records the commit, protocol hash and manifest hashes in its result file.
- Every fit goes through the guards in `micore_fuse.leakage` (input whitelist, train-only rows, held-out pair removal).

## Code

- Python ≥ 3.12. Library code goes in `src/micore_fuse/`, experiment entry points in `experiments/`, tests in `tests/`.
- Write the test first for any non-trivial logic: splits, metrics, gates, descriptors.
- Everything must run on a CPU and be deterministic given the seed.

## Commits

- Write clear, imperative commit messages that describe the change.
- Do not add co-author trailers or tool attribution lines to commits or pull requests.
- Never commit secrets, raw data or large binaries outside `data/manifests/` and `proposal/`.
