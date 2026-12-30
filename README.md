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
- **Risk benchmark:** Tennessee Eastman process data (Rieth et al. 2017, Harvard Dataverse), added by Protocol Amendment 10 for a run-harm certificate; runs with the same run number share a seed across classes (D-050), so only 100 seeds per split are independent.
- **External blind test:** IFAC SafeProcess 2027 diagnostic competition, LiU-ICE track (submission due 29 April 2027).
- **Target journal:** Control Engineering Practice.

## Where things are

| Path | Contents |
|---|---|
| [docs/HANDOFF.md](docs/HANDOFF.md) | Current state, open decisions and next steps for both members. **Read this first.** |
| [plan.md](plan.md) | Full project plan: phases, dates, gates, risks, working arrangement |
| [project.md](project.md) | Scope, research questions, benchmarks, deliverables, constraints, roles |
| [tasklist.md](tasklist.md) | Every task with target week and status |
| [decisions.md](decisions.md) | Log of every project decision with its reason |
| [AGENTS.md](AGENTS.md) | Working rules for contributors and coding assistants |
| [proposal/](proposal/) | Current proposal V8.2 (LaTeX + PDF) and earlier versions in `previous/` |
| [docs/protocol.md](docs/protocol.md) | Study protocol (frozen, tag `protocol-v1`; dated amendments at the end) |
| `src/micore_fuse/` | Library code: data loading (Chambers, LiU-ICE, TEP) and manifests, structural analysis, splits, leakage guards, provenance, baselines, descriptors, gates, statistics, Learn-then-Test, synthetic worlds |
| `experiments/` | Run scripts, one per result file in `results/` (see Setup); `fetch_data.py` downloads and verifies all datasets |
| `tests/` | Unit tests (`pytest`), including the leakage tests |
| `competition/` | SafeProcess 2027 `DiagnosisSystem` adapter and Docker contract (provisional until the 2027 rules are out) |
| `workbench/` | Frozen-evidence viewer and causal development replay; learned workbench in engineering qualification |
| `data/` | `manifests/` tracked (sources, sizes, hashes); `raw/` and `derived/` (converted TEP arrays) are git-ignored |
| `results/` | Frozen outputs of completed studies (`phase3`–`phase6`, `tep`), each with a provenance block |
| [history/](history/) | Read-only record of all pre-V8 work (KG, V3, V4A, V4B, manuscripts, audits) |

## Status

Core fixed-sensor experiments are complete; the full proposal and acquisition extension are not; details and evidence in [tasklist.md](tasklist.md), reasons in [decisions.md](decisions.md).

- **Main claim not supported.** On held-out pairs the physics-informed gate G3 does not significantly beat its frozen comparator (H1, D-036) and the learning-curve prediction is not significant (H2, D-040); both point the predicted way. Only the structural descriptor block survives its placebo, and only descriptively (G3 − G3πI +0.0025 [−0.0004, +0.0066]). No gate beats the simple plug-in rule B3 (G3 − B3 −0.0073 [−0.0182, −0.0005]).
- **Harm.** On the 20 Chambers test recordings, gating roughly halves negative flips compared with always fusing (recordings with a flip 4/20 vs 11/20, D-042). This costs some mean utility: always fusing has the highest held-out utility (0.1842 vs 0.1786 for B3 and 0.1713 for G3, D-063). Both statements hold at a matched override rate. With thresholds fixed on development data, as the protocol asked, the gates harm 6–8/20 recordings and beat always fusing on utility (post hoc check, D-079).
- **Shift (H5).** On LiU-ICE the gap between gates meets the 0.02 tolerance only when the test batch is ranked (D-041). With thresholds fixed on development data both shift studies fail it (deterioration 0.057 and 0.038, D-083). Absolute utility also collapses under the cycle shift.
- **Late secondary analyses (Amendment 12, D-083).** The null also holds for the second classifier family. Classifiers are poorly calibrated under shift, and LiU-ICE false alarms are high (0.47 of fault-free windows in grouped folds).
- **Risk calibration (Tennessee Eastman, D-043/D-044).** Run harm certified on 1,800 calibration runs at α = 0.10, 0.05 and 0.02, realised at 8.8, 4.0 and 2.1 % on 1,800 test runs. **Superseded:** the runs are 100 seeds shared across 18 classes (D-050). Re-analysed with seeds as the unit (Amendment 11, D-051): the comparator gate G1+ passes at α = 0.10 with 30 % of events eligible (test 4.0 % [2.5, 6.3]) and at 0.05 with 15 % (test 2.1 % [0.8, 4.4]), not at 0.02. These passes are retrospective and conditional, not a prospective certificate. The TEP descriptor comparison is withdrawn: G2 used an all-zero block, so it was the same model as G1+ (D-080).
- **Data rule.** Paper evidence comes only from published datasets (D-042); the synthetic studies stay here as internal checks.

- **Paper 1 (D-062, D-063).** Framing approved by both members. The Control Engineering Practice candidate covers Study A (Chambers, LiU-ICE) and Study B (TEP, seed level) only: [`research/amd_2026_12/submission/cep/main.tex`](research/amd_2026_12/submission/cep/main.tex). The AMD sequential study is a separate future paper; the acquisition extension is future work.

**Paper 1 review (29 Dec, draft PR #7):** Four additional retrospective notebook experiments (A–D) and their original derived evidence archives are complete. They do not establish prospective risk certification or descriptor superiority. The historical TEP descriptor comparison used the zero structural block instead of the intended statistical block; see `docs/PAPER1_SECOND_REVIEW_2026-12-28.md`. The seed-level passes are retrospective and conditional. See [release gates and journal comparison](docs/PAPER1_RELEASE_PLAN_2026-12-29.md). Original results remain frozen.

**Next steps and open decisions: [docs/HANDOFF.md](docs/HANDOFF.md).**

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
.venv/bin/python experiments/phase6_protocol_sensitivity.py     # post hoc: test floor, development thresholds
.venv/bin/python -m experiments.phase6_protocol_completion      # late secondary analyses, Amendment 12 (about 13 min)
.venv/bin/python experiments/phase6_ltt.py           # synthetic only, not in the paper (D-042)
.venv/bin/python experiments/phase6_harm.py          # empirical harm on Chambers test recordings

# Tennessee Eastman (Amendment 10): download, convert, develop
.venv/bin/python experiments/fetch_data.py tep_rieth2017
Rscript experiments/convert_tep.R                    # needs R; writes data/derived/tep_rieth2017
.venv/bin/python experiments/tep_development.py
.venv/bin/python experiments/tep_test.py              # opens the testing files (about 1 hour)
```

## AMD secondary research extension (14 Dec 2026)

See [`research/amd_2026_12/`](research/amd_2026_12/README.md) for the archived V1–V6 campaign code, compact evidence, 1,513 exploratory and 360 protected V6 evaluations, CPU reproduction scripts, paired contrasts and vector figures. This is a separate secondary study; the original V8 frozen protocol, primary near-null physics-gate result and original TEP run-harm results remain unchanged (the certificate itself is not valid as stated: runs share seeds across classes, D-050). Physical leakage review, private checkpoint/trace backup and author agreement on manuscript scope are still required.

## Latest integrated research report (14 December 2026)

The separate AMD extension and expanded 58-page author-review report are available in [research/amd_2026_12/](research/amd_2026_12/). [Read the compiled report](research/amd_2026_12/manuscript/expanded_report.pdf), [browse the LaTeX and assets](research/amd_2026_12/manuscript/), and [see the proposed next framework](research/amd_2026_12/docs/UNIFIED_FRAMEWORK_PLAN.md). The original V8 protocol, near-null result and separate TEP certificate remain intact. The next framework is not yet validated.

## Reconciled acquisition workstream (20 Dec 2026)

The three stacked feature PRs were integrated and merged into `main` through PR #6 on 22 Dec (D-061); other branches are deleted, two kept as `archive/*` tags. The workstream is frozen as future work (D-062). See [current qualification plan](docs/qualification_2026-12-20.md). The obsolete run-level TEP certificate is superseded by seed-level analysis. The prior acquisition allocation is withdrawn because AMD protected seed IDs overlap it. New acquisition training/confirmation on real TEP is blocked until provenance and a fresh cohort are verified. Synthetic engineering tests are not scientific evidence.
