# Task list

Status: `[x]` done · `[~]` in progress · `[ ]` not started · `[-]` dropped (reason in decisions.md)
Owners: **A** = Akshat Agrawal, **B** = Badampudi Agasthya Anirudh, **Both**
Week 1 starts Monday 7 December 2026 (week n starts 7 Dec + 7(n−1) days; week 21 = 26 Apr–2 May 2027). Hard dates: TARP final review around April 2027; SafeProcess 2027 competition submission **29 April 2027**.

Update this file with every piece of work and push it with the change (see [AGENTS.md](AGENTS.md)).

## Phase 0: Repository and planning (week 1)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 0.1 | Move all pre-V8 material into `history/` with history preserved | A | 1 | [x] | restructure commit |
| 0.2 | New README, project.md, AGENTS.md, tasklist.md, decisions.md | A | 1 | [x] | restructure commit |
| 0.3 | Confirm `history/tools/verify_v4b_results.py` still reproduces the nine V4B AP scores | A | 1 | [x] | script exits 0 after the move |
| 0.4 | Confirm with the faculty guide: TARP review dates, report format, and each student's school affiliation | Both | 1–2 | [ ] | guide's reply noted here |

## Phase 1: Proposal V8.2 (week 1)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 1.1 | Verify every reference and the new related work against Crossref, DataCite or arXiv | A | 1 | [x] | every DOI and arXiv ID checked 7 Dec 2026; IJC 2018 entry corrected to 93(3):629–639, 2020 |
| 1.2 | Merge V8.1 improvements into the LaTeX source (G1+, G2S, nested holdout, learning curves, placebo, support audit, H5, diagram) | A | 1 | [x] | `proposal/MICoRe_FUSE_Proposal_V8_2.tex` |
| 1.3 | Fixes: placebo for statistical descriptors; pre-specified comparator rule; formal Proposition/Lemma; measurable H5; direct verified facts; SafeProcess section | A | 1 | [x] | V8.2 §1.2 change table |
| 1.4 | Layout: no orphaned headings, no broken filenames, no overfull boxes; render every page | A | 1 | [x] | 24 pages, 0 overfull boxes |
| 1.5 | Review V8.2 and approve or request changes | B | 1–2 | [ ] | |

## Phase 2: Data, structure and protocol freeze (weeks 1–2)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 2.1 | Python 3.12 environment; `pyproject.toml`; `src/micore_fuse/` skeleton; test runner | A | 1 | [x] | `pyproject.toml`; `.venv` Python 3.12.13 via uv; `requirements-lock.txt`; `pytest` 5 passed |
| 2.2 | Download Chambers `lt_interventions_standard_v1` (check MD5 `476664d0…`) and record SHA-256 per file | B | 1 | [x] | `data/manifests/chambers_lt_interventions_standard_v1.json` (MD5 matched; 59 CSVs) |
| 2.3 | Download LiU-ICE `trainingdata_2027.zip` (61,341,355 bytes) and record SHA-256 for all 41 CSVs + fault-time file | B | 1 | [x] | `data/manifests/liuice_trainingdata_2027.json` (size matched; 42 files); model files in `liuice_model.json` |
| 2.4 | Check the licence and terms of use for both datasets | B | 1 | [x] | D-019; column mapping D-020 |
| 2.5 | FDT structural isolability matrices for S and S∪G on `engine_model.py` | B | 2 | [x] | `results/structure/liuice_isolability.json` (all 128 sets); contrasts proposed in D-022 (needs B's review) |
| 2.6 | Chambers graph-reachability signatures for the 20 targets; confirm edges against the paper's appendix | B | 2 | [x] | `results/structure/chambers_signatures.json`; D-021 (13 pairs gained, 9 never) |
| 2.7 | Write `docs/protocol.md`: endpoints, independent units, nested splits, held-out pairs, comparator family and selection rule, MDE, seeds, multiplicity | Both | 2 | [ ] | |
| 2.8 | **Freeze the protocol**: commit it and record the hash in decisions.md; lock the held-out recordings and pairs | Both | 2 | [ ] | decisions.md entry |
| 2.9 | Leakage tests: no held-out recording or pair reaches training, scaling, descriptor fitting or threshold selection | A | 2 | [ ] | `tests/` passing |

## Phase 3: Baselines and disagreement audit (weeks 3–4)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 3.1 | Windowing and features (causal 5 s windows, 1 s stride; per-run balancing) | B | 3 | [ ] | |
| 3.2 | Incumbent f0 and fused f1 (logistic regression, histogram gradient boosting) with matched budgets | B | 3 | [ ] | |
| 3.3 | Audit disagreements: actual eligible pairs, recordings per pair, correction and flip counts | B | 4 | [ ] | |
| 3.4 | **Go/no-go A (data integrity) and B (enough correction opportunities)** | Both | 4 | [ ] | decisions.md entry |

## Phase 4: Analytical and synthetic validation (week 5)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 4.1 | Gaussian incremental-KL identity and Bayes-error formula checked by Monte Carlo | A | 5 | [ ] | |
| 4.2 | Shrinkage-risk curve R(n) versus simulation | A | 5 | [ ] | |
| 4.3 | Synthetic worlds (8/12/16 classes; varying separation, noise and descriptor accuracy) | A | 5 | [ ] | |

## Phase 5: Gates on development data (weeks 6–7)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 5.1 | Shared features and gates B0–B3, G0, G1, G1+ | A | 6 | [ ] | |
| 5.2 | Descriptors: structural ΔI, statistical ΔD and baseline D; MSO residual evidence for LiU-ICE | Both | 6 | [ ] | |
| 5.3 | Gates G2, G2S, G3, G4, G5 | A | 7 | [ ] | |
| 5.4 | Placebos: G3P (structural block shuffled) and G2S-π (statistical block shuffled), 100 permutations each | A | 7 | [ ] | |
| 5.5 | Development report; apply the frozen comparator-selection rule | Both | 7 | [ ] | |

## Phase 6: Primary comparison (weeks 8–10)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 6.1 | Open the held-out pairs; run the primary comparison of G3 against the selected comparator; secondary G3 vs G1+ and G3 vs G2S (Holm) | Both | 8 | [ ] | |
| 6.2 | Learning curves over independent recordings | A | 9 | [ ] | |
| 6.3 | **Go/no-go C (G3 beats the frozen comparator and the placebos)** | Both | 9 | [ ] | decisions.md entry |
| 6.4 | Learn-then-Test risk control on synthetic data | A | 10 | [ ] | |
| 6.5 | H5 robustness: LiU-ICE leave-magnitude-out and WLTP→FTP-75 cycle shift | B | 10 | [ ] | |
| 6.6 | **Go/no-go D (risk claims backed by enough independent units)** | Both | 10 | [ ] | decisions.md entry |

## Phase 7: SafeProcess 2027 competition entry (weeks 11–13 and 20–21; submit by 29 April)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 7.1 | Register interest with the organisers and confirm the 2027 rules and test-data format | B | 11 | [ ] | |
| 7.2 | `competition/` `DiagnosisSystem` wrapper (Initialization; Input returns detection and isolation) | Both | 11–12 | [ ] | |
| 7.3 | Run in the organisers' Docker evaluation harness; compute FAR, TDR, FIA and total score locally with leave-recording-out validation | B | 12–13 | [ ] | |
| 7.4 | Two-page technical description | Both | 20 | [ ] | |
| 7.5 | **Submit code, results and description by 29 April 2027** | Both | 21 | [ ] | receipt |

## Phase 8: Workbench, TARP report and review (weeks 14–18)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 8.1 | Diagnostic workbench (single Streamlit app): replay a recording, compare incumbent and fused models, show descriptors and the gate decision | Both | 14–15 | [ ] | |
| 8.2 | Whole-repository code audit and reproducibility check from a clean clone | A | 15 | [ ] | |
| 8.3 | TARP report draft | Both | 15–16 | [ ] | |
| 8.4 | TARP final review and demo | Both | 16–18 | [ ] | |

## Phase 9: Manuscript (weeks 16–21, submit in May if gate E passes)

| # | Task | Owner | Week | Status | Evidence |
|---|---|---|---|---|---|
| 9.1 | Figures and tables generated only from `results/` | A | 16–17 | [ ] | |
| 9.2 | Draft in Control Engineering Practice format | Both | 17–19 | [ ] | |
| 9.3 | **Go/no-go E (replication or transparent limitations)**; author checks of every citation, licence and number | Both | 21 | [ ] | decisions.md entry |
| 9.4 | Submit to Control Engineering Practice (or record the decision to narrow or redirect) | Both | May | [ ] | |
