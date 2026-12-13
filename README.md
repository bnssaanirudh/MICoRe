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
- **Risk benchmark:** Tennessee Eastman process data (Rieth et al. 2017, Harvard Dataverse), added by Protocol Amendment 10 for a run-harm certificate on independent runs.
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
| `src/micore_fuse/` | Library code: data loading (Chambers, LiU-ICE, TEP) and manifests, structural analysis, splits, leakage guards, provenance, baselines, descriptors, gates, statistics, Learn-then-Test, synthetic worlds |
| `experiments/` | Run scripts, one per result file in `results/` (see Setup); `fetch_data.py` downloads and verifies all datasets |
| `tests/` | Unit tests (`pytest`), including the leakage tests |
| `competition/` | SafeProcess 2027 `DiagnosisSystem` entry and Docker setup (planned) |
| `workbench/` | Initial frozen-evidence viewer and development sensor replay; learned diagnostic interface pending |
| `data/` | `manifests/` tracked (sources, sizes, hashes); `raw/` and `derived/` (converted TEP arrays) are git-ignored |
| `results/` | Frozen outputs of completed studies (`phase3`–`phase6`, `tep`), each with a provenance block |
| [history/](history/) | Read-only record of all pre-V8 work (KG, V3, V4A, V4B, manuscripts, audits) |

## Status

The core fixed-sensor comparisons are complete; the full proposal is not. The [completion plan](docs/completion_plan_2026-12-13.md) separates missing analyses, acquisition research, integration and final delivery. Details and evidence are in [tasklist.md](tasklist.md), reasons in [decisions.md](decisions.md).

- **Main claim not supported.** On held-out pairs the physics-informed gate G3 does not significantly beat its frozen comparator (H1, D-036) and the learning-curve prediction is not significant (H2, D-040); both point the predicted way. Only the structural descriptor block survives its placebo, and only descriptively (G3 − G3πI +0.0025 [−0.0004, +0.0066]). No gate beats the simple plug-in rule B3 (G3 − B3 −0.0073 [−0.0182, −0.0005]).
- **Harm.** On the 20 Chambers test recordings, gating roughly halves negative flips compared with always fusing (recordings with a flip 4/20 vs 11/20, D-042).
- **Shift (H5).** Passes on LiU-ICE for the gap between gates, but absolute utility collapses under shift (D-041).
- **Risk certificate (Tennessee Eastman, D-043/D-044).** Run harm certified on 1,800 independent calibration runs at α = 0.10, 0.05 and 0.02, test estimates were 8.8, 4.0 and 2.1 % on 1,800 test runs (the last is above its 2% target); the descriptor gate again equals its comparator. See the [framing note](docs/paper_framing.md) for the certificate assumptions and interpretation.
- **Data rule.** Paper evidence comes only from published datasets (D-042); the synthetic studies stay here as internal checks.

Working framing: near-null plus a separate TEP risk study, selected by Anirudh on 12 Dec; Akshat's acknowledgement is pending (6.10). The [reconciliation and cross-check](docs/team_reconciliation_2026-12-12.md), [source register](docs/source_verification_2026-12-12.md), [draft proposal addendum](proposal/V8_2_revision_addendum_draft.md) and [competition preparation](competition/README.md) record completed work and the remaining member/source checks.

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
Rscript experiments/convert_tep.R                    # needs R; writes data/derived/tep_rieth2017
.venv/bin/python experiments/tep_development.py
.venv/bin/python experiments/tep_test.py              # opens the testing files (about 1 hour)
```

## Paper assets

Run `python tools/build_paper_assets.py` after installing `.[paper]` to rebuild the initial tables and SVG figures from frozen JSON only. No TEP raw files or R are required. See [paper/README.md](paper/README.md) for provenance and remaining figure work, and the [supplied-packet review](docs/idea_packet_review_2026-12-12.md) for the architectural scope assessment.

## V8 acquisition implementation

Started at the user's request on 12 December: see the [implementation plan](docs/acquisition_implementation_plan.md). The first slice provides a leakage-tested replay engine, immutable revealed observations, missing-value masks, budget/cost accounting and fixed/seeded-random policies in `src/micore_fuse/acquisition/`. After committing the code, `python experiments/acquisition_smoke.py` runs the engineering-only check on a manifest-verified Chambers development recording. It needs no TEP or R, fits no models and does not report accuracy or risk control. New research training waits for task 10.3's split/protocol freeze.

The first engineering smoke is [recorded here](results/acquisition/engineering_smoke.json): both reference policies replay 64 development samples with 12 paid queries and exactly respect the 12-unit proxy budget; resets reproduce their action-trace hashes. The full test suite passes 85 tests. This completes plan tasks 10.1–10.2; TEP data readiness and new split/protocol freeze are next.

The [13 December completion plan](docs/completion_plan_2026-12-13.md) adds causal masked-history features and offline sequential revision accounting, with separate truth input and explicit denominators. Run `python tools/check_extension_readiness.py` for metadata and calibration-feasibility preflight; candidate-only status exits 2. The candidate has 50 calibration groups, below the packet's best-case 59/104 requirement for one/ten policies at a 5% target and 95% confidence. No new classifier or acquisition policy has been trained. Current local validation is 140 passing tests across the main and preflight runs, with the three structural tests excluded because Fault Diagnosis Toolbox is unavailable; this does not supersede the earlier complete 85-test run or establish independent reproduction.
