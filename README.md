# MICoRe-FUSE

**When Should an Added Sensor Change the Diagnosis? Physics-Guided Safe Sensor Fusion for Reliable Industrial Fault Isolation**

TARP (Technical Answers for Real World Problems) research project, VIT Vellore.

| Team member | Registration |
|---|---|
| Badampudi Agasthya Anirudh | 23MID0054 |
| Akshat Agrawal | 23MIC0079 |

## What this project studies

An industrial diagnoser running on its existing sensors (the *incumbent*) can be upgraded with an added sensor group (the *fused* model). Whenever the two disagree, accepting the fused diagnosis can either fix an error (a correction) or break a diagnosis that was correct (a negative flip). MICoRe-FUSE learns a gate that decides, for each disagreement, whether to accept the update. The central question is whether physical knowledge improves this decision for rare or unseen fault pairs. That knowledge comes from structural fault isolability and incremental distinguishability, and is shared through hierarchical partial pooling.

- **Primary benchmark:** Causal Chambers light tunnel, `lt_interventions_standard_v1` (real physical testbed, 20 intervention targets).
- **Industrial validation:** LiU-ICE engine air-path benchmark (2027 training data, 41 recordings).
- **External blind test:** IFAC SafeProcess 2027 diagnostic competition, LiU-ICE track (submission due 29 April 2027).
- **Target journal:** Control Engineering Practice.

## Where things are

| Path | Contents |
|---|---|
| [plan.md](plan.md) | Full project plan: phases, dates, gates, risks, working arrangement |
| [project.md](project.md) | Scope, research questions, benchmarks, deliverables, constraints, roles |
| [tasklist.md](tasklist.md) | Every task with target week and status. **Start here to see progress.** |
| [decisions.md](decisions.md) | Log of every project decision with its reason |
| [AGENTS.md](AGENTS.md) | Working rules for contributors and coding assistants |
| [proposal/](proposal/) | Current proposal V8.2 (LaTeX + PDF) and earlier versions in `previous/` |
| [docs/protocol.md](docs/protocol.md) | Study protocol (frozen, tag `protocol-v1`) |
| `src/micore_fuse/` | Library code: data loading and manifests, structural analysis, splits, leakage guards, provenance, baselines, synthetic worlds; gates and evaluation next |
| `experiments/` | Run scripts, one per result file in `results/` (see Setup); `fetch_data.py` downloads and verifies all datasets |
| `tests/` | Unit tests (`pytest`), including the leakage tests |
| `competition/` | SafeProcess 2027 `DiagnosisSystem` entry and Docker setup (planned) |
| `workbench/` | Interactive diagnostic workbench demo (planned) |
| `data/` | `manifests/` tracked (sources, sizes, hashes); `raw/` is git-ignored |
| `results/` | Frozen outputs of completed studies |
| [history/](history/) | Read-only record of all pre-V8 work (KG, V3, V4A, V4B, manuscripts, audits) |

## Status

Proposal V8.2 complete ([PDF](proposal/MICoRe_FUSE_Proposal_V8_2.pdf)). Both datasets are downloaded and verified (manifests in `data/manifests/`); structure analysis, the frozen protocol, baselines, the disagreement audit (phase 3) and the analytical and synthetic validation (phase 4) and the gate family on development data (phase 5; gates G4 and G5 dropped, D-032) are done. On development data no gate beats the plug-in rule. Phase 6 (test set) is done: on held-out pairs G3 does not significantly beat its comparator (H1) and the learning-curve prediction (H2) is not significant, though both point the predicted way; H5 passes (D-036 to D-041). Paper evidence comes only from published datasets (D-042): the synthetic studies stay in the repository as internal checks, Chambers risk is reported as empirical harm, and the Tennessee Eastman benchmark (Amendment 10, D-043/D-044) adds a risk certificate on 1,800 independent runs: run harm certified at α = 0.10, 0.05, 0.02 and realised at 8.8, 4.0 and 2.1 % on test, while the descriptor gate again does not beat its comparator. Current status lives in [tasklist.md](tasklist.md).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[structure,dev]"
.venv/bin/python experiments/fetch_data.py   # downloads into data/raw/, checks sizes and MD5
.venv/bin/python -m pytest

# phase 2 results (each script checks the raw data against data/manifests/ first)
.venv/bin/python experiments/structure_liuice.py
.venv/bin/python experiments/structure_chambers.py
.venv/bin/python experiments/lock_splits.py      # must reproduce the SHA-256 recorded in D-024
.venv/bin/python experiments/identity_probe.py
.venv/bin/python experiments/phase3_chambers_audit.py
.venv/bin/python experiments/phase3_liuice_audit.py
# phase 4 (synthetic only, no data needed)
.venv/bin/python experiments/phase4_synthetic.py
# phase 5 (development data only; the full run takes several hours)
.venv/bin/python experiments/phase5_development.py --bench chambers --perms 25
.venv/bin/python experiments/phase5_development.py --bench liuice --perms 25
.venv/bin/python experiments/phase5_development.py --bench chambers --perms 100 --budget draws   # sensitivity run (25-draw budget)
# phase 6 (opens the test set; placebo runs take several hours)
.venv/bin/python experiments/phase6_test.py          # seen-pair (in-distribution) secondary result
.venv/bin/python experiments/phase6_heldout.py --perms 25   # primary endpoint, held-out pairs
.venv/bin/python experiments/phase6_learning_curve.py
.venv/bin/python experiments/phase6_h5.py
.venv/bin/python experiments/phase6_ltt.py           # synthetic only, not in the paper (D-042)
.venv/bin/python experiments/phase6_harm.py          # empirical harm on Chambers test recordings

# Tennessee Eastman (Amendment 10): download, convert, develop
.venv/bin/python experiments/fetch_data.py tep_rieth2017
Rscript experiments/convert_tep.R
.venv/bin/python experiments/tep_development.py
.venv/bin/python experiments/tep_test.py              # opens the testing files
```
