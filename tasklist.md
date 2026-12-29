# Task list

Status: `[x]` done · `[~]` in progress · `[ ]` not started · `[-]` dropped (reason in decisions.md)
Tasks are done in order, by whoever is next; no fixed owners. Whoever stops leaves the next unticked task for the other to pick up.
Week 1 starts Monday 7 December 2026 (week n starts 7 Dec + 7(n−1) days; week 21 = 26 Apr–2 May 2027). Hard dates: TARP final review around April 2027; SafeProcess 2027 competition submission **29 April 2027**.

Update this file with every piece of work and push it with the change (see [AGENTS.md](AGENTS.md)).

## Where we are (23 Dec 2026)

Paper scope (D-063): Paper 1 is Study A plus Study B, drafted in `research/amd_2026_12/submission/cep/`; the AMD sequential study is a separate future paper.

Phases 0–6 are done, well ahead of the week plan; all results are frozen in `results/` with clean provenance. Headline: the physics-informed gate (G3) does not beat its frozen comparator on held-out pairs (H1, H2 not supported, D-036, D-040); gating roughly halves harm compared with always fusing; Tennessee Eastman gave a run-harm certificate that holds on test (D-044), but its 1,800 runs turned out to be 100 shared seeds × 18 classes, so it was re-analysed with seeds as the unit: it still holds at α = 0.10 and 0.05, with half the fusion allowed, and fails at 0.02 (D-050, D-051). The other member's AMD extension (V1–V6, D-045 to D-049) is archived separately in `research/amd_2026_12/`. Paper evidence comes only from published datasets (D-042).

22 Dec: PR #6 (the other member's V8 acquisition stack, paper assets, workbench, competition adapter and TARP report draft; PRs #1–#3 inside it) merged into `main`; every other branch deleted, the two with unmerged work kept as `archive/*` tags (D-061). The acquisition extension (phases 10–11) has engineering code tested on generated fixtures only; its real-data work was frozen as future work on 22 Dec (D-062). The paper framing (6.10) is approved by both members.

## Fixes and full audit (29 Dec 2026, D-079, D-080)

| Task | Status | Evidence / remaining gate |
|---|---|---|
| Withdraw the old TEP descriptor claim everywhere | [x] | README, framing, TARP draft, workbench, paper assets (D-080) |
| Measure the missing test-pair floor and development-fixed thresholds | [x] | `results/phase6/protocol_sensitivity_chambers.json`: primary null unchanged; harm 6–8/20 instead of 4/20 at development-fixed thresholds (D-079) |
| Explain the logistic-regression mismatch | [x] | `results/phase3/logreg_reproducibility.json`: solver tolerance; strict CI check stays red (D-079) |
| TEP licence | [x] | Public-domain dedication; authors re-read it in a browser before submission (D-080) |
| LiU-ICE derived-data permission | [ ] | Ask the organisers; no redistribution terms are published |

## Paper 1 P0/P1 preflight (28 Dec 2026)

Anirudh confirmed the two-paper route and author order: Akshat first, Anirudh second; separate corresponding author details pending. No funding reported. See `docs/PAPER1_PREFLIGHT_2026-12-28.md` (D-066–D-068). Aggregate checks passed, and the candidate now discloses the TEP G2 descriptor mismatch and retrospective matched-rate implementation. G1+ risk evidence is retained conditionally. No frozen results modified. All-author approval, full citation/licence checks, raw-data cross-check, final template build and DOI remain open.

## Second Paper 1 review (28 Dec 2026; D-069)

Independent source-code/aggregate re-review narrows D-067/068: primary held-out gate fits share globally selected hyperparameters, test floor omitted, B1 all scored pairs only; batch-fixed bootstrap descriptive. TEP development folds cross seed groups, seed analysis retrospective after prior test access. New penalty sensitivity and deletion diagnostic PASS, 2% unattainable at n=100 for implemented test even at zero loss. Candidate and highlights corrected; prospective validation design proposed, not frozen. See `docs/PAPER1_SECOND_REVIEW_2026-12-28.md`. Gates A/B and E author review, raw verification, fresh seed provenance, complete citation/licence audit and template build remain open.

## Paper 1 release qualification (29 Dec 2026, D-073)

A–D archives are complete (D-071/072). Previous PR head compiled the actual CEP candidate in GitHub Actions (10 pages, run 52458399461). CEP remains recommended after journal scope comparison. See `docs/PAPER1_RELEASE_PLAN_2026-12-29.md`.

| Task | Status | Evidence / remaining gate |
|---|---|---|
| Paper 1 A–D archive closure | [x] | Dedicated CI full archive check passed, 38 summaries reconstructed and 165 tests passed; see release plan |
| Final CEP candidate / figure inspection | [~] | Candidate compiled to 10 pages, artifacts uploaded, font/overfull warnings identified; pdfLaTeX build and human visual check pending |
| Journal selection and requirements | [x] | Publisher scope and guide checked; recommendation CEP, pending authors' final publication decision |
| Cover letter and submission checklist | [~] | Author draft and release gates recorded; no submission authorized |
| Selected raw-data rerun | [~] | D-075: new pinned-provider, disposable-checkout CPU workflow for six historical Study A outputs; local comparison tests pass; remote run pending |
| Seed provenance, complete rights/citation clearance | [ ] | Historical seed grouping remains conditional; no new cohort or prospective certificate |
| Author approval and archival DOI | [ ] | Issue #5 and gate E remain open |

## Handoff to Anirudh (23 Dec 2026)

Everything below is on `main` (last change: this handoff). Since your PR #6:

1. **Merged and cleaned up (D-061).** PR #6 merged with a merge commit; PRs #2 and #3 closed as included; all branches except `main` deleted. Two had commits not in `main` and are kept as tags: `archive/micore-fuse-complete-2026-12-04` and `archive/micore-fuse-phase5-reproducibility-2026-12-09` (`git fetch --tags` to get them). Research CI no longer lists the deleted `research/amd-v6-evidence` branch.
2. **Decisions taken (D-062, D-063).** Akshat approved your framing (6.10 closed). The acquisition extension (phases 10–11) is frozen as future work: code and fixture tests stay, no real-data fitting. Paper 1 = Study A + Study B only; your AMD sequential study becomes its own future paper, with you as the natural lead.
3. **Paper 1 draft rewritten** in `research/amd_2026_12/submission/cep/main.tex` (12 pages, about 4,500 words; highlights updated). Every number re-checked against `results/`. New in the text: always fusing has the highest held-out Chambers utility (0.1842 vs 0.1786 B3, 0.1713 G3), so gating trades utility for fewer harmed recordings; on TEP the analysers rarely change the diagnosis (0.9 % disagreement), which weakens the null descriptor endpoint. Two related-work papers that could be read in full are cited (Coursey et al., DX 2025; Aryal et al., 2026), plus the Rieth dataset paper. CI builds it with the Elsevier class.
4. **Workbench** works in a browser (all three tabs). Install with `pip install -e ".[workbench]"`; `use_container_width` replaced by `width="stretch"`.

5. **Full audit (D-064).** Clean clone passes 162/162 tests; every reproduced result matches the committed files, including the primary held-out run; paper figures regenerated with the locked matplotlib. Task 8.1 done: the workbench has an 'Incumbent vs fused' tab (run `python experiments/workbench_export.py` once, about 15 min, then `streamlit run workbench/app.py`).

**Please do, in this order:**
- Read the Paper 1 draft end to end and confirm the scope (D-063), or log a superseding decision.
- Agree or object to dropping 11.2 and 11.3 (rows marked "proposed" in `proposal/V8_2_revision_addendum_draft.md`); then task 9.1 can edit the proposal LaTeX.
- 3.4: cross-check gates A/B (the cross-check you own).
- 9.4: read KG-EIGNN, IPIGN, Khan et al., Palmer & Bollas and Awasthi et al. (sign-in walls blocked automated reading) before any of them is cited; check the live CEP guide for authors in a browser.
- Fill the declarations block together (affiliations, corresponding author, CRediT, funding, AI-use statement), then issue #5 sign-off.

**Notes.** The 58-page master report (`research/amd_2026_12/manuscript/main.tex`) is checksum-locked by `validate_public_bundle.py`, so it still names the deleted branch; its PR #4 link works. Checks before pushing: `.venv/bin/python -m pytest` (162 pass) and `.venv/bin/python research/amd_2026_12/scripts/validate_public_bundle.py` (PASS).

**Next up, in order:**
1. 9.1 — the other member agrees to the addendum rows for 11.2 and 11.3 (`proposal/V8_2_revision_addendum_draft.md`); then edit the proposal LaTeX.
2. 9.4 — read the five related-work papers behind sign-in walls before citing them; licence and number checks.
3. Declarations in the CEP candidate (affiliations, corresponding author, CRediT, funding, competing interests, AI-use statement) and a check of the live CEP guide for authors (it blocks automated access).
4. An archived release of the repository with a DOI (for example Zenodo) for the data availability statement, made at submission.
5. 3.4 and 1.5 — the other member's cross-check of gates A/B and a human read of the proposal.
6. Phase 7 — competition entry (registration from week 11; provisional adapter in `competition/`).

## Phase 0: Repository and planning (week 1)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 0.1 | Move all pre-V8 material into `history/` with history preserved | 1 | [x] | restructure commit |
| 0.2 | New README, project.md, AGENTS.md, tasklist.md, decisions.md | 1 | [x] | restructure commit |
| 0.3 | Confirm `history/tools/verify_v4b_results.py` still reproduces the nine V4B AP scores | 1 | [x] | script exits 0 after the move |
| 0.4 | Confirm with the faculty guide: TARP review dates, report format, and each student's school affiliation | 1–2 | [ ] | pending: needs the guide's reply |
| 0.5 | Share the repository status (phases 0–6, D-036 to D-044) with the other member and reconcile it with their 11 Dec V8 team idea packet, which proposes a broader design (temporal GNN, world model, acquisition policy, TEP as primary) that has not been run | 2 | [x] | the other member reconciled it (`docs/team_reconciliation_2026-12-12.md`, D-055); PR #6 merged into `main` on 22 Dec (D-061) |

## Phase 1: Proposal V8.2 (week 1)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 1.1 | Verify every reference and the new related work against Crossref, DataCite or arXiv | 1 | [x] | every DOI and arXiv ID checked 7 Dec 2026; IJC 2018 entry corrected to 93(3):629–639, 2020 |
| 1.2 | Merge V8.1 improvements into the LaTeX source (G1+, G2S, nested holdout, learning curves, placebo, support audit, H5, diagram) | 1 | [x] | `proposal/MICoRe_FUSE_Proposal_V8_2.tex` |
| 1.3 | Fixes: placebo for statistical descriptors; pre-specified comparator rule; formal Proposition/Lemma; measurable H5; direct verified facts; SafeProcess section | 1 | [x] | V8.2 §1.2 change table |
| 1.4 | Layout: no orphaned headings, no broken filenames, no overfull boxes; render every page | 1 | [x] | 24 pages, 0 overfull boxes |
| 1.5 | Review V8.2 and approve or request changes | 1–2 | [ ] | pending: a human read of the rebuilt PDF (updated 7 Dec by the audit, D-026) |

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
| 3.4 | **Go/no-go A (data integrity) and B (enough correction opportunities)** | 4 | [~] | D-029 (supersedes D-027): criteria for A and B met; aggregate split/support/utility cross-check passed 28 Dec (D-067); raw-data and human cross-check still required |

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
| 6.6 | **Go/no-go D (risk claims backed by enough independent units)** | 10 | [x] | D-041, revised by D-042: no synthetic evidence in the paper; risk on published data comes from 6.9 (TEP certificate, D-044, re-analysed with seeds as the unit in D-051) |
| 6.7 | Empirical harm on the 20 Chambers test recordings (D-010, D-042) | 10 | [x] | `results/phase6/harm_chambers.json`: recordings with a flip B1 11/20, B3/G1+/G3 4/20 [0.06, 0.44] |
| 6.8 | Tennessee Eastman added (Amendment 10, D-043): download, manifest, loader, development run | 10 | [x] | `results/tep/development.json` (clean, 23c5f8f): f₀/f₁ hgb macro-F1 0.973/0.974, disagreement rate 0.9% (780 events), 10/153 pairs eligible; G1+ and G2 pick identical penalties and acceptances (T1 development s_d = 0); r\* 0.225 at β = 2 |
| 6.9 | TEP calibration and test: T1 (G2 − G1+), T2, Learn-then-Test on 1,800 calibration runs | 10 | [x] | `results/tep/test.json` (clean, d29a321); D-044: T1 = 0 exactly (not supported); run harm certified at α 0.10/0.05/0.02, realised 8.8/4.0/2.1 % on 1,800 test runs |
| 6.11 | ~~TEP certificate after D-050~~ done: re-analysed with seeds as the unit (Amendment 11, D-051); certified at α = 0.10 (30 % eligible) and 0.05 (15 %), not at 0.02. Kept at α = 0.10 and 0.05 (user, 17 Dec). **TEP certificate after D-050** (runs sharing a simulationRun share a seed; 100 independent seeds per split, not 1,800): either pre-register a cluster-level re-analysis (Amendment 11, seeds as units) before running it, or report TEP run harm empirically only, as for Chambers | 2 | [x] | `results/tep/seed_ltt.json`; kept at α = 0.10 and 0.05 |
| 6.10 | **Decide the paper framing**: pre-registered near-null with the structural-placebo finding and the seed-level TEP certificate (D-051), or a pure negative result | 2 | [x] | both members: Anirudh chose near-null plus the seed-level TEP study (EXT-045); Akshat approved 22 Dec (D-062). Framing in `docs/paper_framing.md` |

## Phase 7: SafeProcess 2027 competition entry (weeks 11–13 and 20–21; submit by 29 April)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 7.1 | Register interest with the organisers and confirm the 2027 rules and test-data format | 11 | [ ] | |
| 7.2 | `competition/` `DiagnosisSystem` wrapper (Initialization; Input returns detection and isolation) | 11–12 | [ ] | |
| 7.3 | Run in the organisers' Docker evaluation harness; compute FAR, TDR, FIA and total score locally with leave-recording-out validation | 12–13 | [ ] | |
| 7.4 | Two-page technical description | 20 | [ ] | |
| 7.5 | **Submit code, results and description by 29 April 2027** | 21 | [ ] | receipt |

## Phase 8: Workbench, TARP report and review (weeks 14–18)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 8.1 | Diagnostic workbench (single Streamlit app): replay a recording, compare incumbent and fused models, show descriptors and the gate decision | 14–15 | [x] | `workbench/app.py`: frozen evidence, incumbent vs fused (development events from `experiments/workbench_export.py`, frozen gate settings, self-checked against phase 5), masked development replay with query budget, fixture demo; smoke check and browser check 23 Dec (D-064) |
| 8.2 | Whole-repository code audit and reproducibility check from a clean clone | 15 | [x] | D-054: clean clone 56/56 tests; 8 result files reproduce exactly; 3 bugs fixed (CI on main, unit-test CI, seed-audit path); 23 Dec re-audit after the merge (D-064): clean clone 162/162, all 12 re-run phase 2–6 and TEP-seed results, including the primary held-out run, reproduce exactly, figures regenerated with the locked matplotlib; 24 Dec: TEP, phase 4, phase 5 and synthetic LTT also re-run (D-065), only the pre-D-035 development intervals differ, as expected |
| 8.3 | TARP report draft | 15–16 | [~] | `tarp/author_review_report.md` (other member, 20 Dec); 23 Dec aligned with Paper 1 (D-063): protocol wording, always-fuse utility trade-off, D-064 audit, journal scope. Format and length wait for the guide |
| 8.4 | TARP final review and demo | 16–18 | [ ] | |

## Phase 9: Manuscript (weeks 16–21, submit in May if gate E passes)

| # | Task | Week | Status | Evidence |
|---|---|---|---|---|
| 9.0 | Verify before citing: the TEP faults 3, 9, 15 exclusion against its primary source (currently "common practice", D-043), Downs & Vogel (1993) for the process, Rieth et al. (2017) dataset citation; and the related work from the 11 Dec idea packet (KG-EIGNN 2026, IPIGN 2026, multi-level temporal graph networks 2026, physics-guided calibrated residual CRNNs 2026, two active sensor-selection papers) | 3 | [x] | D-052 (TEP: Chiang & Braatz 2003 for faults 3/9/15, Downs & Vogel 1993, Rieth et al. 2017) and D-053 (seven related-work papers, metadata). Each paper's content still to be read when it is cited (9.4) |
| 9.1 | Proposal revision note (V8.3 or an addendum): synthetic benchmark and synthetic Learn-then-Test out of the evidence (D-042), TEP added (D-043, D-044), G4/G5 dropped (D-032) | 3 | [ ] | needs both members' agreement before the proposal is edited |
| 9.2 | Figures and tables generated only from `results/` | 16–17 | [~] | TEP seed-level figure from `results/tep/seed_ltt.json` (`experiments/fig_tep_seed_ltt.py`); Study A table numbers checked against `results/phase6/` (D-054); 28 Dec: three revised vector figures generated from frozen metrics; locked-environment build pending (D-068) |
| 9.3 | Draft in Control Engineering Practice format | 17–19 | [~] | double-column candidate, abstract/highlights/declarations revised; actual Elsevier build and author approval pending (D-068) |
| 9.4 | **Go/no-go E (replication or transparent limitations)**; author checks of every citation, licence and number | 21 | [~] | 23 Dec: Coursey et al. (DX 2025) and Aryal et al. (2026) read and cited in the CEP candidate (ref23, ref24). KG-EIGNN, IPIGN, Khan et al., Palmer & Bollas and Awasthi et al. are behind sign-in walls: read before citing. 28 Dec: key aggregate checks passed, official journal guide reviewed, TEP mismatch and matched-rate limitation documented; full citation/licence and author checks still open (D-067/068) |
| 9.5 | Submit to Control Engineering Practice (or record the decision to narrow or redirect) | May | [ ] | |

## AMD secondary research extension (14 Dec 2026)

The original V8 phases, primary near-null result and TEP results remain unchanged (the TEP certificate was later re-analysed with seeds as the unit, D-051). This extension is recorded separately; the completed jobs do not establish all original proposal claims.

| # | Task | Status | Evidence |
|---|---|---|---|
| AMD.1 | Run V6 exploratory and frozen numeric-group confirmation | [x] | 1,513 + 360 completed; archive verification and tables in research/amd_2026_12/ |
| AMD.2 | Preserve source versions, compact metrics, hashes, and paper tables in the repository | [x] | `research/amd_2026_12/`: complete available source snapshots, exact compact metric archives, protected per-job/group tables, contrasts, figures and CPU verifier; private backup remains AMD.3 |
| AMD.3 | Verify full checkpoints/raw traces and preserve private off-instance backup | [ ] | Full files absent from compact archives; replace truncated full V2 archive |
| AMD.4 | Audit physical splits, labels, leakage, source licences and simulator seed independence | [ ] | Especially hydraulic valve; do not retune protected outcomes |
| AMD.5 | Reconcile V8 proposal and the secondary AMD study with both authors; decide paper scope | [ ] | No retroactive change to frozen V8 protocol |
| AMD.6 | Reproduce tables and figures from committed evidence, finish manuscript and review claims | [~] | CPU verifier passed on matching public layout; 108 paired contrasts and 3 vector figures generated. Manuscript and author claim review pending |

## Expanded integrated report and next research direction (14 Dec 2026)

| # | Task | Status | Evidence |
|---|---|---|---|
| AMD.7 | Preserve expanded author-review report and visual atlas | [x] | 58-page PDF, exact LaTeX source, 43 vector figures, 31 tables and nine extra CSVs in `research/amd_2026_12/manuscript/` |
| AMD.8 | Verify paper-facing code, asset checksums and reconstruction from clean checkout | [~] | Public-evidence clean-checkout GitHub Actions job passed (run 49457443665): 137 asset checksums, 1,873 jobs, 360 evaluations, 18,000 group records and reproduced core/expanded CSVs. TeX dependency correction committed; current workflow and author review remain to be checked |
| AMD.9 | Recover full raw predictions/checkpoints privately and audit physical benchmark splits | [ ] | Required for classwise confusion, calibration, detection-time and final leakage claims |
| AMD.10 | Evaluate proposed unified risk-controlled budget-aware sequential framework | [ ] | `research/amd_2026_12/docs/UNIFIED_FRAMEWORK_PLAN.md`; new protocol, independent confirmation cohort and matched controls required; no new experiment or certificate claimed |
| AMD.11 | Final journal selection, manuscript compression, references and author approval | [ ] | Control Engineering Practice remains candidate; no submission implied |
| AMD.12 | Automated public-bundle validation and reproducibility CI | [x] | `scripts/validate_public_bundle.py`, `.github/workflows/micore-research-validation.yml`; public-evidence job passed, first TeX build exposed missing lmodern.sty and dependency setup was corrected. See current Actions status for compilation. |

## Pre-submission review (15 Dec 2026)

| Task | Status | Evidence |
|---|---|---|
| Public evidence and master report clean checkout | [x] | Both jobs passed in Actions run 49457708458; 58 pages compiled. |
| Physical raw-source split audit | [x] | Run 49458410797; exact UCI archive, zero duplicate processed cycles, 489/780 test cycles share fitting condition combinations. |
| Bibliography metadata review | [~] | 20 entries reviewed; corrections recorded; full citation-to-claim review and source licence checks remain. 17 Dec: ref21 (Chiang & Braatz 2003) added; CVPR pages and UCI year corrected; Learn-then-Test entry confirmed (D-052, D-054). |
| Journal candidate | [~] | `research/amd_2026_12/submission/cep/` separate draft and highlights; build and live journal guide/author declarations still need verification. 17 Dec: Elsevier build passes in CI on main (D-054); Study B on D-051. Live journal guide and declarations still open. 23 Dec: rewritten as Paper 1 (Studies A and B only, D-063): methods, harm, learning-curve and LiU-ICE tables added from `results/`, every number re-checked, the always-fuse utility trade-off stated; 12 pages, compiles with no undefined references. |
| Simulator independence | [x] | Resolved 17 Dec (D-050): runs sharing a simulationRun share one seed across all 21 classes; independent units are the 500 seeds per file. Study B re-analysed with seeds as the unit (D-051). Manuscript candidate updated to D-051 on 17 Dec (abstract, Study B, table, discussion, threats, highlight); the stale `tep_certificate.pdf` figure was removed from the candidate and should be regenerated from `results/tep/seed_ltt.json` if wanted. The 58-page master report is unchanged and still shows the run-level analysis. |
| Private evidence backup | [ ] | Backup helper committed; execute on AMD and verify off-instance archive. |
| Both authors' sign-off | [ ] | Issue #5 created; genuine author approval required. |

## Phase 10: V8 budgeted acquisition extension (started 12 Dec 2026)

This workstream implements the supplied packet under EXT-048/EXT-049. It does not relabel prior opened test sets or change the old study. Detailed acceptance criteria: [implementation plan](docs/acquisition_implementation_plan.md).

| # | Task | Status | Evidence |
|---|---|---|---|
| 10.1 | Engineering replay contract and implementation plan | [x] | `docs/acquisition_implementation_plan.md`, `docs/acquisition_protocol_v1.md`; protocol hash in EXT-049 |
| 10.2 | Replay engine, fixed/random reference policies and published-development smoke | [x] | `src/micore_fuse/acquisition/`; 23 new tests (85 total pass); clean `results/acquisition/engineering_smoke.json` from `0246855`: both policies replay 64 samples, spend 12/12 proxy units and reproduce their traces |
| 10.3 | TEP source/data readiness; prior-use audit; freeze extension splits and research protocol | [~] | Dataverse V1 file metadata matched 4/4; exact key-grid audit passed all four synthetic file shapes. Actual TEP grid, conversion and seed provenance, and split freeze still pending. No fitting. Frozen as future work (D-062). |
| 10.4 | Classical/masked and simple temporal classification baselines | [~] | Causal masked-history feature extractor and leakage/missingness tests implemented. No fit or baseline research result; training still depends on 10.3. Frozen as future work (D-062). |
| 10.5 | Matched-budget random/fixed/entropy/structural acquisition pilot | [ ] | Depends on 10.4 and verified signatures/distributions. Frozen as future work (D-062). |
| 10.6 | Retain/revise/defer metrics and independent episode calibration | [~] | Offline state-checked accounting, explicit rate denominators and trace CLI implemented. Calibration feasibility calculator exposes 50-group withdrawn candidate shortfall; independent population, policy family and target still need freeze. No certificate. Frozen as future work (D-062). |
| 10.7 | Predictor and graph ablations with complexity gates | [ ] | Persistence/linear before GRU/TCN/GNN; downstream acquisition benefit required. Frozen as future work (D-062). |
| 10.8 | Robustness, LiU-ICE exploration and independent replication | [ ] | New frozen stress schedules and grouped inference. Frozen as future work (D-062). |
| 10.9 | Tested CPU replay demo and reproducible packaging | [~] | Streamlit AppTest passed on manifest-verified Chambers development data, including query budget and reset, without Git metadata. Browser check passed 22 Dec (all three tabs, paid query 12→11, advance, fixture replay; no console or server errors). Real learned diagnostics pending. |
| 10.10 | Conditional action-model/intervention extension | [ ] | Optional; validated simulator and separate protocol required |

## Phase 11: Proposal reconciliation and completion controls (13 December)

| # | Task | Status | Evidence |
|---|---|---|---|
| 11.1 | Map V8.2 and packet requirements to actual evidence and an ordered completion plan | [x] | `docs/completion_plan_2026-12-13.md`; broad phase completion wording corrected without changing historical task outcomes |
| 11.2 | Resolve the missing V8.2 E5/RQ2 crossed-class explanatory analysis | [~] | proposed drop: never run, and running it after the outcomes are known would be post hoc (addendum, D-062); needs Anirudh's agreement |
| 11.3 | Resolve outstanding full synthetic gate/world-count/corruption and recording-count curve obligations | [~] | proposed drop: synthetic results are not paper evidence (D-042); generators stay as internal checks (addendum, D-062); needs Anirudh's agreement |
| 11.4 | Validate current engineering source and workbench; preserve separate limits on scientific reproduction | [~] | 140 tests pass across main/preflight checks; three structural tests excluded for missing Fault Diagnosis Toolbox. Streamlit AppTest passes on manifest-verified development data. Full independent experiment rerun remains open (EXT-053). |

## 20 December integration and qualification
| Workstream | Status | Evidence |
|---|---|---|
| Reconcile PRs #1–#3 | [x] | Integration branch merges stacked head and current main; corrected seed-level exporter and historical decision namespaces; frozen evidence untouched |
| Private archive backup | [~] | FAST and Dense V2 recovered privately; 660 inner files + exact outer hashes verified; V3–V6 full files still unlocated |
| Acquisition cohort and protocol | [~] | Candidate withdrawn due to prior AMD overlap; qualification protocol drafted; new cohort/protocol freeze required before real fitting |
| Learned masked baselines and policy comparisons | [~] | CPU generated-fixture qualification implementation; no real benchmark fit or research claim |
| Risk-controlled sequential revision | [~] | Group-any-harm calibrated bounds and fail-closed retain; real independent calibration required |
| Temporal graph and next-observation model | [~] | Minimal graph-message MLP and ridge forecast/persistence engineering ablations; no industrial GNN/world-model claim |
| Workbench | [~] | Frozen evidence, masked replay and trained fixture demo; browser check passed 22 Dec; real learned diagnosis pending |
| SafeProcess | [~] | Provisional adapter and container contract; organiser schema, actual trained model, official Docker/harness/registration remain pending |
| TARP and journal | [~] | Author-review report draft; Anirudh explicitly requested author-review status; no submission or Akshat approval |
| Independent replication | [~] | Public evidence verifier rerun; fresh model training replication remains open |

### Verified execution, 20 Dec

- Full integrated local suite: 162 passed, no skips. Public AMD evidence regenerated successfully; fixture AppTest and competition contract tests passed.
- Deterministic engineering experiment was run twice, the second from published commit `6c1af67b`; outputs match except the producing commit field. Exact saved output: `results/acquisition/sequential_fixture_qualification.json` (SHA-256 `0405a29b391e21ba4b56d2972488a269c62bf6a1616a5832cce67bd62af7ebf98`). Generated fixtures only; 24 fit, 8 development, 16 calibration and 12 test seed groups. All five candidates failed calibration; fallback retained the incumbent. Negative utility and non-converged graph-MLP optimisation are retained; no real-data claim.
- PR #6 is a mergeable draft; #1–#3 remain open for review rather than being closed or merged into main without team acknowledgement.

## Paper 1 expanded validation (28 December 2026)

| Workstream | Status | Evidence |
|---|---|---|
| Notebook A: group-held-out TEP retrospective benchmark | [x] | 20/20 shards, 50 historical seed groups, four classifiers; integrity audit of 92 files and 558,000 metric rows passed. Exact aggregate tables and receipt: `results/paper1/tep_grouped_notebook_a/`; interpretation: `docs/PAPER1_NOTEBOOK_A_EVIDENCE_2026-12-28.md`. Source notebook archived; independent scientific replication remains open. |
| Notebook B risk calibration | [x] | 80 operating points, 240 recalculated tests, 24 recalculated decisions; 187,200 records; historical calibration only. |
| Notebook C Chambers structural ablations | [x] | 8/8 shards; 68,800 records; matched structural-vs-placebo effects small; no robust superiority. |
| Notebook D LiU-ICE recording-held-out validation | [x] | 20/20 shards, 41 recordings evaluated once per classifier across outer folds, 88,480 records; mixed results. |
| Consolidated manuscript and evidence | [~] | 902,480 metric records, 269 manifest hashes, all four notebook sources and compact summaries archived; manuscript and figure updated; actual Elsevier PDF build and final review pending. |
| Complete A–D experiment-output archive | [x] | All four original ZIPs and four individual PDF figures, with SHA-256 manifest, in `results/paper1/full_evidence/`; no source data or smoke inputs; no change to retrospective claims. |
| Independent confirmation and author approval | [ ] | No new independent cohort; corresponding author details and coauthor approval pending. |

- [x] D-076: Add explicit scoring/estimands, all-reference citation/rights ledger, author-review supplement and simulated referee checklist; standalone CEP packaging/PNG rendering CI.
- [ ] D-076: Resolve independent physical checkpoint mismatch (first raw run failed strict non-selected LR macro-F1; do not relax checks); review follow-up receipt, all PDF pages, unresolved rights, author declarations and final approval. No new cohort or protected tuning.

- [x] D-077: Render/inspect four standalone manuscript figures; repair expanded summary legend overlap and check regenerated plot. Whole manuscript page review remains open.

- [x] D-078: Document extended raw reproduction discrepancies and verified selected HGB audit fields; correct physical harm rerun prerequisite ordering.
- [ ] D-078: Review next raw receipt; investigate both non-selected LR deviations and the harm output without retuning. Final full-PDF visual review, rights and author approval remain open.

## Paper 1 accelerated evidence pass (29 Dec 2026; D-081)

See `docs/PAPER1_ACCELERATED_PLAN_2026-12-29.md`. Proposed 24–48-hour work window, not a deadline; no primary endpoint, protocol or frozen results changed.

| Task | Status | Evidence / remaining gate |
|---|---|---|
| P0: archive-only preflight | [x] | 6,036 compact beta-2 rows checked; two targeted tests passed; two local audit runs returned identical receipts. New remote CI pending. |
| P1: actual coverage–harm–utility grid views and penalty sensitivity | [ ] | Inventory full archives, select no new test threshold; group by recording/seed, benchmark/family. |
| P2: calibration audit and omitted metrics inventory | [~] | Raw/temperature shard/head ECE, Brier and NLL counts reproduced; tables, interpretation and availability review pending. |
| P3: conditional perturbation and timing checks | [ ] | Only with verified runnable models/raw data, rights, provenance and a documented prior protocol amendment if necessary. Otherwise defer. |
| P4: cross-review and CEP package | [ ] | Raw LR strict check remains red; rights, all-page human inspection and both-author approval pending. No merge/submission. |
