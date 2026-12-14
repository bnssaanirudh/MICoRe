# MICoRe-FUSE engineering preflight — 14 December 2026

Audited main `443653f258bdaf7a145c71d292ccebf2688ba4bf` and stacked draft #3 `0baee71b52cf28458704e2e13d9ed91791861646`. No frozen outcomes changed. This standalone utility is not integrated into GitHub and is not a paper experiment. It runs only a fixed tensor forward/backward engineering check and the repository's existing readiness CLI, if supplied. It never trains a model. Requires installed PyTorch, SciPy, and pytest for tests; keep the server's working ROCm build.

## Run on AMD server

From an environment with the correct project dependencies installed, obtain the reviewed draft branch `feature/tep-readiness-workbench` (or its later reviewed successor). Review the repository's instructions. Restore checksum-pinned TEP files and install R where necessary. Do not overwrite the committed checksum manifest. The existing readiness gate is intentionally candidate-only until the new protocol is frozen.

```bash
python -m pytest -q test_preflight.py
python preflight.py --repo /path/to/MICoRe --require-amd --output amd_preflight.json
```

Exit 2 indicates missing prerequisites or failed checks. Even exit 0 does not authorize model training: the new split, source/seed audit, calibration family, endpoints, and prior-use audit must be reviewed and frozen independently. Save `amd_preflight.json`, AMD SMI telemetry, Git SHA, config, checkpoints, per-episode decisions, and results under a persistent storage path. The tensor test is not a performance benchmark.

## Proposed, not frozen, split discussion

Existing candidate: 150 training groups, 50 development, 50 calibration, 50 test. Alternative for discussion: 100/25/125/50 using globally disjoint numeric IDs 201–300, 301–325, 326–450, 451–500 respectively, training-source files for training/development and test-source files for calibration/test. This is NOT an approved split; verify prior use, actual data availability and random-state dependence before adoption. Under the illustrative exact binomial/Bonferroni rule, 125 independent representative Bernoulli groups can tolerate at most two harmful groups for one policy, one for three policies, or zero for ten. Different estimands, stratified sampling and correlated groups need a valid alternative analysis, not an assumption of i.i.d. episodes. Small test sample also limits precision.

## Local validation

16 tests passed on CPU. Local AMD gate deliberately refused execution (no ROCm GPU). Git clone blocked by DNS, R and raw/converted TEP files unavailable. No actual AMD execution, real-data model fit, or new research result is claimed. The two local JSON reports are engineering evidence only.
