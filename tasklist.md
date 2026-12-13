# Task list

Status: `[x]` done · `[~]` in progress · `[ ]` not started · `[-]` dropped (reason in decisions.md)
Tasks are done in order, by whoever is next; no fixed owners. Whoever stops leaves the next unticked task for the other to pick up.
Week 1 starts Monday 7 December 2026 (week n starts 7 Dec + 7(n−1) days; week 21 = 26 Apr–2 May 2027). Hard dates: TARP final review around April 2027; SafeProcess 2027 competition submission **29 April 2027**.

Update this file with every piece of work and push it with the change (see [AGENTS.md](AGENTS.md)).

## Where we are (13 Dec 2026)

The core fixed-sensor comparisons are complete, but the original proposal is not fully discharged: E5 explanatory analysis, parts of the synthetic ladder, delivery and review obligations remain open (Phase 11 below). Frozen results remain in `results/`; the seen-pair secondary provenance caveat in D-035 remains. Headline: the physics-informed gate (G3) does not beat its frozen comparator on held-out pairs (H1, H2 not supported, D-036, D-040); gating roughly halves harm compared with always fusing; Tennessee Eastman supplies a separately reported run-harm calibration study on 1,800 runs (D-044); its 2% target has a 2.11% test estimate, and formal wording awaits the stated assumption check. Paper evidence comes only from published datasets (D-042).

**Active implementation (user requested the packet implementation on 12 Dec):**
0. Follow the ordered [completion plan](docs/completion_plan_2026-12-13.md). Engineering features and offline revision accounting are implemented; they are not trained classifiers or calibrated policies. The candidate's 50 calibration groups cannot meet the packet's illustrated 5%/95% zero-harm target even for one policy (59 groups required); resolve the split before freeze.
1. Follow [the acquisition plan](docs/acquisition_implementation_plan.md), tasks 10.1–10.10. Tasks 10.1–10.2 are complete: replay/reference policies, 23 new tests and a clean-provenance published-development smoke.
2. Complete TEP readiness and freeze disjoint extension splits before any new model fit (10.3), then classification and acquisition baselines (10.4–10.5).

**Existing study / writing follow-up:**
1. Review the [12 December reconciliation](docs/team_reconciliation_2026-12-12.md) and [paper framing](docs/paper_framing.md). Anirudh selected near-null plus a separate TEP study; Akshat's acknowledgement remains open (6.10, 0.5).
2. Finish 3.4 and 1.5: automated cross-check completed (all 62 tests pass, including structure and reporting); member acknowledgement and human PDF review still needed.
3. Finish the [source register](docs/source_verification_2026-12-12.md) (9.0): Dataverse/DataCite revalidation, IPIGN and remaining Crossref metadata checks, plus the balanced-class certificate assumption check.
4. Jointly adopt or revise the [draft proposal addendum](proposal/V8_2_revision_addendum_draft.md) (9.1), then edit/rebuild the proposal.
5. Use the [competition preparation note](competition/README.md) for 7.1; interest email and organiser confirmation remain outstanding. Obtain the current harness before 7.2.
6. Core 9.2 assets are ready in [paper/](paper/README.md); review captions during manuscript preparation.


## Phase 0: Repository and planning (week 1)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 0.1 | Move all pre-V8 material into `history/` with history preserved | 1 | [x] | restructure commit |
| 0.2 | New README, project.md, AGENTS.md, tasklist.md, decisions.md | 1 | [x] | restructure commit |
| 0.3 | Confirm `history/tools/verify_v4b_results.py` still reproduces the nine V4B AP scores | 1 | [x] | script exits 0 after the move |
| 0.4 | Confirm with the faculty guide: TARP review dates, report format, and each student's school affiliation | 1–2 | [ ] | pending: needs the guide's reply |
| 0.5 | Share the repository status (phases 0–6, D-036 to D-044) with the other member and reconcile it with their 11 Dec V8 team idea packet, which proposes a broader design (temporal GNN, world model, acquisition policy, TEP as primary) that has not been run | 2 | [~] | Reconciliation and detailed supplied-packet review in `docs/team_reconciliation_2026-12-12.md` and `docs/idea_packet_review_2026-12-12.md`; other member acknowledgement pending |

## Phase 1: Proposal V8.2 (week 1)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 1.1 | Verify every reference and the new related work against Crossref, DataCite or arXiv | 1 | [x] | every DOI and arXiv ID checked 7 Dec 2026; IJC 2018 entry corrected to 93(3):629–639, 2020 |
| 1.2 | Merge V8.1 improvements into the LaTeX source (G1+, G2S, nested holdout, learning curves, placebo, support audit, H5, diagram) | 1 | [x] | `proposal/MICoRe_FUSE_Proposal_V8_2.tex` |
| 1.3 | Fixes: placebo for statistical descriptors; pre-specified comparator rule; formal Proposition/Lemma; measurable H5; direct verified facts; SafeProcess section | 1 | [x] | V8.2 §1.2 change table |
| 1.4 | Layout: no orphaned headings, no broken filenames, no overfull boxes; render every page | 1 | [x] | 24 pages, 0 overfull boxes |
| 1.5 | Review V8.2 and approve or request changes | 1–2 | [~] | Source review requests changes; revision map in `proposal/V8_2_revision_addendum_draft.md`; human PDF read/approval still pending |

## Phase 2: Data, structure and protocol freeze (weeks 1–2)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 2.1 | Python 3.12 environment; `pyproject.toml`; `src/micore_fuse/` skeleton; test runner | 1 | [x] | `pyproject.toml`; `.venv` Python 3.12.13 via uv; `requirements-lock.txt`; `pytest` 5 passed |
| 2.2 | Download Chambers `lt_interventions_standard_v1` (check MD5 `476664d0…`) and record SHA-256 per file | 1 | [x] | `data/manifests/chambers_lt_interventions_standard_v1.json` (MD5 matched; 59 CSVs) |
| 2.3 | Download LiU-ICE `trainingdata_2027.zip` (61,341,355 bytes) and record SHA-256 for all 41 CSVs + fault-time file | 1 | [x] | `data/manifests/liuice_trainingdata_2027.json` (size matched; 42 files); model files in `liuice_model.json` |
| 2.4 | Check the licence and terms of use for both datasets | 1 | [x] | D-019; column mapping D-020 |
| 2.5 | FDT structural isolability matrices for S and S∪G on `engine_model.py` | 2 | [x] | `results/structure/liuice_isolability.json` (all 128 sets); contrast frozen in D-022 |
| 2.6 | Chambers graph-reachability signatures for the 20 targets; confirm edges against the paper's appendix | 2 | [x] | `results/structure/chambers_signatures.json` from the authors' published graph; D-021 (13 pairs gained, 9 never) |
| 2.7 | Write `docs/protocol.md`: endpoints, independent units, nested splits, held-out pairs, comparator family and selection rule, MDE, seeds, multiplicity | 2 | [x] | `docs/protocol.md`; judgement calls in D-023 |
| 2.8 | **Freeze the protocol**: commit it and record the hash in decisions.md; lock the held-out recordings and pairs | 2 | [x] | D-024; tag `protocol-v1`; `results/protocol/splits.json` |
| 2.9 | Leakage tests: no held-out recording or pair reaches training, scaling, descriptor fitting or threshold selection | 2 | [x] | `src/micore_fuse/leakage.py`, `tests/test_leakage.py` (18 tests pass); identity probe passed, D-025 |

## Phase 3: Baselines and disagreement audit (weeks 3–4)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 3.1 | Windowing and features (causal 5 s windows, 1 s stride; per-run balancing) | 3 | [x] | `src/micore_fuse/data/liuice.py`, `data/chambers.py`; window tests |
| 3.2 | Incumbent f0 and fused f1 (logistic regression, histogram gradient boosting) with matched budgets | 3 | [x] | `src/micore_fuse/baselines.py`; `experiments/phase3_*_audit.py`; D-027, rerun after the HGB fix in D-029 |
| 3.3 | Audit disagreements: actual eligible pairs, recordings per pair, correction and flip counts | 4 | [x] | `results/phase3/chambers_audit.json` (52 eligible pairs after the D-029 fix, folds committed), `liuice_audit.json` |
| 3.4 | **Go/no-go A (data integrity) and B (enough correction opportunities)** | 4 | [~] | 12 Dec cross-check: manifests/splits verified, 52 eligible Chambers pairs; all 62 tests pass in the recovered Python 3.12 environment, including FDT structure checks; member acknowledgement pending |

## Phase 4: Analytical and synthetic validation (week 5)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 4.1 | Gaussian incremental-KL identity and Bayes-error formula checked by Monte Carlo | 5 | [x] | `results/phase4/synthetic.json` (360 checks, max \|z\| 4.01 under the 4.19 Bonferroni limit; D-028) |
| 4.2 | Shrinkage-risk curve R(n) versus simulation | 5 | [x] | `results/phase4/synthetic.json` (32 cells, max \|z\| 2.71; gap shrinks with n, is 0 without a descriptor, grows with R²) |
| 4.3 | Synthetic worlds (8/12/16 classes; varying separation, noise and descriptor accuracy) | 5 | [x] | `src/micore_fuse/synthetic.py`, 9 cells × 200 worlds in `results/phase4/synthetic.json` |

## Phase 5: Gates on development data (weeks 6–7)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 5.1 | Shared features and gates B0–B3, G0, G1, G1+ | 6 | [x] | `results/phase5/development_{chambers,liuice}.json` (D-030, D-031) |
| 5.2 | Descriptors: structural ΔI, statistical ΔD and baseline D (MSO residual evidence dropped, D-032) | 6 | [x] | ΔI and ΔD done (`src/micore_fuse/descriptors.py`); MSO residual evidence dropped (5.6) |
| 5.3 | Gates G2, G2S, G3 (G4, G5 dropped, D-032) | 7 | [x] | G2, G2S, G3 done on both benchmarks; G4 and G5 dropped (5.7) |
| 5.4 | Placebos: G3πI (structural block shuffled) and G3πD (statistical block shuffled), 25 permutations each (Amendment 4; the protocol's 100 stay as the 25-draw sensitivity run) | 7 | [x] | `results/phase5/development_chambers.json`, `development_liuice.json` (rerun after the D-033 fix) |
| 5.5 | Development report; apply the frozen comparator-selection rule | 7 | [x] | D-031: C* = G1+ on Chambers (G2S 0.1739 < G1+ 0.1813); G2S on LiU-ICE (exploratory) |
| 5.6 | LiU-ICE MSO residual generators and residual evidence ρ_ij(X), feasibility check first (proposal: only if numerically feasible) | 7 | [-] | Not feasible: model has no parameter values and 22 look-up functions without bodies (D-032, proposed) |
| 5.7 | Gates G4 and G5 on LiU-ICE development data (needs 5.6) | 7 | [-] | Dropped with 5.6 (D-032, Protocol Amendment 5) |
| 5.8 | Audit before phase 6: fix defects, rerun phase 5, log limitations | 7 | [x] | D-033: two bugs fixed (placebo strata, LiU-ICE bootstrap strata); rerun reproduces every gate result |

## Phase 6: Primary comparison (weeks 8–10)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 6.1 | Open the held-out pairs; run the primary comparison of G3 against the selected comparator; secondary G3 vs G1+ and G3 vs G2S (Holm) | 8 | [x] | `results/phase6/test_chambers_heldout.json`; D-036 (corrects D-035): H1 not supported on held-out pairs, G3 − G1+ +0.0014 [−0.0008, +0.0048]; seen-pair result in `test_chambers.json` |
| 6.2 | Learning curves over independent recordings | 9 | [x] | `results/phase6/learning_curve_chambers.json`; D-037, D-040: H2 not supported (+0.0060 [−0.0032, +0.0194]); gain over G2S shrinks monotonically with data |
| 6.3 | **Go/no-go C (G3 beats the frozen comparator and the placebos)** | 9 | [x] | D-040: no-go for the headline claim; write up as a pre-registered near-null |
| 6.4 | Learn-then-Test risk control on synthetic data | 10 | [x] | `results/phase6/ltt_synthetic.json`; D-039, D-041: valid (worst violation 0.055 ≤ 0.10). Internal check only, excluded from the paper (D-042) |
| 6.5 | H5 robustness: LiU-ICE leave-magnitude-out and WLTP→FTP-75 cycle shift | 10 | [x] | `results/phase6/h5_liuice.json`; D-038, D-041: passes both shifts (δ̂ −0.0054, −0.0047); absolute utility collapses under shift |
| 6.6 | **Go/no-go D (risk claims backed by enough independent units)** | 10 | [x] | D-041, revised by D-042: no synthetic evidence in the paper; risk on published data comes from 6.9 (TEP certificate, D-044) |
| 6.7 | Empirical harm on the 20 Chambers test recordings (D-010, D-042) | 10 | [x] | `results/phase6/harm_chambers.json`: recordings with a flip B1 11/20, B3/G1+/G3 4/20 [0.06, 0.44] |
| 6.8 | Tennessee Eastman added (Amendment 10, D-043): download, manifest, loader, development run | 10 | [x] | `results/tep/development.json` (clean, 23c5f8f): f₀/f₁ hgb macro-F1 0.973/0.974, disagreement rate 0.9% (780 events), 10/153 pairs eligible; G1+ and G2 pick identical penalties and acceptances (T1 development s_d = 0); r\* 0.225 at β = 2 |
| 6.9 | TEP calibration and test: T1 (G2 − G1+), T2, Learn-then-Test on 1,800 calibration runs | 10 | [x] | `results/tep/test.json` (clean, d29a321); D-044: T1 = 0 exactly (not supported); run harm certified at α 0.10/0.05/0.02, realised 8.8/4.0/2.1 % on 1,800 test runs |
| 6.10 | **Decide the paper framing**: pre-registered near-null with the structural-placebo finding and the TEP certificate, or a pure negative result | 2 | [~] | Anirudh selected near-null plus separate TEP certificate study on 12 Dec; `docs/paper_framing.md`, D-045; Akshat acknowledgement pending |

## Phase 7: SafeProcess 2027 competition entry (weeks 11–13 and 20–21; submit by 29 April)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 7.1 | Register interest with the organisers and confirm the 2027 rules and test-data format | 11 | [~] | Official pages checked; `competition/README.md` contains unsent interest/clarification note; registration and organiser reply pending |
| 7.2 | `competition/` `DiagnosisSystem` wrapper (Initialization; Input returns detection and isolation) | 11–12 | [ ] | |
| 7.3 | Run in the organisers' Docker evaluation harness; compute FAR, TDR, FIA and total score locally with leave-recording-out validation | 12–13 | [ ] | |
| 7.4 | Two-page technical description | 20 | [ ] | |
| 7.5 | **Submit code, results and description by 29 April 2027** | 21 | [ ] | receipt |

## Phase 8: Workbench, TARP report and review (weeks 14–18)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 8.1 | Diagnostic workbench (single Streamlit app): replay a recording, compare incumbent and fused models, show descriptors and the gate decision | 14–15 | [ ] | |
| 8.2 | Whole-repository code audit and reproducibility check from a clean clone | 15 | [ ] | |
| 8.3 | TARP report draft | 15–16 | [ ] | |
| 8.4 | TARP final review and demo | 16–18 | [ ] | |

## Phase 9: Manuscript (weeks 16–21, submit in May if gate E passes)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 9.0 | Verify before citing: the TEP faults 3, 9, 15 exclusion against its primary source (currently "common practice", D-043), Downs & Vogel (1993) for the process, Rieth et al. (2017) dataset citation; and the related work from the 11 Dec idea packet (KG-EIGNN 2026, IPIGN 2026, multi-level temporal graph networks 2026, physics-guided calibrated residual CRNNs 2026, two active sensor-selection papers) | 3 | [~] | `docs/source_verification_2026-12-12.md`: primary exclusion source found; KG-EIGNN/CRNN Crossmark checked; registry access, IPIGN and some metadata checks pending |
| 9.1 | Proposal revision note (V8.3 or an addendum): synthetic benchmark and synthetic Learn-then-Test out of the evidence (D-042), TEP added (D-043, D-044), G4/G5 dropped (D-032) | 3 | [~] | `proposal/V8_2_revision_addendum_draft.md` prepared; both members must adopt before LaTeX/PDF changes |
| 9.2 | Figures and tables generated only from `results/` | 16–17 | [x] | `tools/build_paper_assets.py`, `paper/assets/`: 6 source-traced CSV tables (29 rows), 4 SVG figures, captions, Markdown and hash manifest; 7 reporting tests; byte-identical repeat export |
| 9.3 | Draft in Control Engineering Practice format | 17–19 | [ ] | |
| 9.4 | **Go/no-go E (replication or transparent limitations)**; author checks of every citation, licence and number | 21 | [ ] | decisions.md entry |
| 9.5 | Submit to Control Engineering Practice (or record the decision to narrow or redirect) | May | [ ] | |

## Phase 10: V8 budgeted acquisition extension (started 12 Dec 2026)

This workstream implements the supplied packet under D-048/D-049. It does not relabel prior opened test sets or change the old study. Detailed acceptance criteria: [implementation plan](docs/acquisition_implementation_plan.md).

| # | Task | Status | Evidence |
|---|---|---|---|
| 10.1 | Engineering replay contract and implementation plan | [x] | `docs/acquisition_implementation_plan.md`, `docs/acquisition_protocol_v1.md`; protocol hash in D-049 |
| 10.2 | Replay engine, fixed/random reference policies and published-development smoke | [x] | `src/micore_fuse/acquisition/`; 23 new tests (85 total pass); clean `results/acquisition/engineering_smoke.json` from `0246855`: both policies replay 64 samples, spend 12/12 proxy units and reproduce their traces |
| 10.3 | TEP source/data readiness; prior-use audit; freeze extension splits and research protocol | [~] | Dataverse V1 file metadata matched 4/4; exact key-grid audit passed all four synthetic file shapes. Actual TEP grid, conversion and seed provenance, and split freeze still pending. No fitting. |
| 10.4 | Classical/masked and simple temporal classification baselines | [~] | Causal masked-history feature extractor and leakage/missingness tests implemented. No fit or baseline research result; training still depends on 10.3. |
| 10.5 | Matched-budget random/fixed/entropy/structural acquisition pilot | [ ] | Depends on 10.4 and verified signatures/distributions |
| 10.6 | Retain/revise/defer metrics and independent episode calibration | [~] | Offline state-checked accounting, explicit rate denominators and trace CLI implemented. Calibration feasibility calculator exposes 50-group candidate shortfall; independent population, policy family and target still need freeze. No certificate. |
| 10.7 | Predictor and graph ablations with complexity gates | [ ] | Persistence/linear before GRU/TCN/GNN; downstream acquisition benefit required |
| 10.8 | Robustness, LiU-ICE exploration and independent replication | [ ] | New frozen stress schedules and grouped inference |
| 10.9 | Tested CPU replay demo and reproducible packaging | [~] | Streamlit AppTest passed on manifest-verified Chambers development data, including query budget and reset, without Git metadata. Browser check and learned diagnostics pending. |
| 10.10 | Conditional action-model/intervention extension | [ ] | Optional; validated simulator and separate protocol required |

## Phase 11: Proposal reconciliation and completion controls (13 December)

| # | Task | Status | Evidence |
|---|---|---|---|
| 11.1 | Map V8.2 and packet requirements to actual evidence and an ordered completion plan | [x] | `docs/completion_plan_2026-12-13.md`; broad phase completion wording corrected without changing historical task outcomes |
| 11.2 | Resolve the missing V8.2 E5/RQ2 crossed-class explanatory analysis | [ ] | No dedicated script/result found; do not count descriptor/gate results as this model. Any post-outcome analysis needs explicit exploratory status and a logged analysis plan. |
| 11.3 | Resolve outstanding full synthetic gate/world-count/corruption and recording-count curve obligations | [ ] | D-028 names unfinished gate/world replication; generator checks alone do not complete it. Remains internal under D-042; completion or explicit scope amendment required. |
| 11.4 | Validate current engineering source and workbench; preserve separate limits on scientific reproduction | [~] | 140 tests pass across main/preflight checks; three structural tests excluded for missing Fault Diagnosis Toolbox. Streamlit AppTest passes on manifest-verified development data. Full independent experiment rerun remains open (D-053). |
