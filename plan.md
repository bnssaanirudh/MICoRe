# Project plan

The full plan for MICoRe-FUSE, from 7 December 2026 to the journal submission.

- **Why** each choice was made: [decisions.md](decisions.md).
- **Status** of each task: [tasklist.md](tasklist.md).
- **Research design** in detail: [proposal V8.2](proposal/MICoRe_FUSE_Proposal_V8_2.pdf).

Update this file whenever a phase, milestone, date or risk changes, and add a line to the change log at the bottom.

## 1. Goal in one paragraph

An incumbent fault classifier runs on existing sensors S. A fused classifier also uses an added sensor group G. When the two disagree, a gate decides whether to accept the fused diagnosis.

We test one main claim: physical knowledge improves that decision for rare and held-out fault pairs, compared with equally regularised non-physical transfer. The physical knowledge is structural isolability and incremental distinguishability, shared across fault pairs by hierarchical shrinkage. The test runs on:
- Causal Chambers (primary),
- LiU-ICE (industrial validation),
- synthetic worlds (theory checks),
- the SafeProcess 2027 competition (blind external test).

## 2. Deliverables and hard dates

| Deliverable | Due |
|---|---|
| Proposal V8.2 | 7 Dec 2026 (done) |
| Frozen protocol `docs/protocol.md` | 20 Dec 2026 |
| SafeProcess 2027 entry: code, results, ≤2-page description | **29 Apr 2027** (external deadline) |
| Diagnostic workbench demo | 22 Mar 2027 |
| TARP report and final review | around April 2027 (confirm with guide) |
| Journal manuscript, Control Engineering Practice | May 2027, only if gate E passes |

## 3. Phases and timeline

Week n starts on Monday 7 Dec 2026 + 7(n−1) days.

| Phase | Weeks | Dates | Outcome | Gate at end |
|---|---|---|---|---|
| 0. Repository and planning | 1 | 7–13 Dec | Organised repo; tracking files | done |
| 1. Proposal V8.2 | 1 | 7–13 Dec | Verified, fixed proposal | done |
| 2. Data, structure, protocol | 1–2 | 7–20 Dec | Data manifests; isolability matrices; **frozen protocol**; held-out recordings locked | done (D-024, tag `protocol-v1`) |
| 3. Baselines and disagreement audit | 3–4 | 21 Dec–3 Jan | f0 and f1 on both benchmarks; disagreement-pair support | **A** data integrity, **B** opportunity |
| 4. Analytical and synthetic validation | 5 | 4–10 Jan | Gaussian KL and Bayes-error identities; shrinkage-risk curve | Theory matches simulation |
| 5. Gates on development data | 6–7 | 11–24 Jan | Full gate family and both placebos; comparator chosen by the frozen rule | Development report |
| 6. Primary comparison and shift | 8–10 | 25 Jan–14 Feb | Held-out pair transfer; learning curves; LTT on synthetic data; H5 shift | **C** physics beats comparator; **D** risk claims valid |
| 7. Competition entry | 11–13, 20–21 | 15 Feb–7 Mar; 19 Apr–2 May | `DiagnosisSystem` in Docker; local FAR/TDR/FIA; submission | Submitted by 29 Apr |
| 8. Workbench and TARP | 14–18 | 8 Mar–11 Apr | Demo; reproducibility audit; TARP report and review | TARP passed |
| 9. Manuscript | 16–21 | 29 Mar–2 May | CEP-format paper from frozen results | **E** replication or transparent limits |

Weeks 3–4 fall over the holidays, so lighter progress there is expected. Phase 4 can move into those weeks if baselines finish early.

## 4. How each phase is done

### Phase 2: data, structure and protocol
1. **Environment.** Python 3.12 managed by `uv`, with `pyproject.toml`. The package lives in `src/micore_fuse/` and tests in `tests/`.
2. **Data.** Download Causal Chambers `lt_interventions_standard_v1` and check its published MD5. Download LiU-ICE `trainingdata_2027.zip`. Write `data/manifests/*.json`, recording the source URL, size and SHA-256 of every file. Raw data stay in `data/raw/` and are not committed.
3. **Licences.** Record the terms of use for both datasets in decisions.md before using them.
4. **Structure.**
   - FDT structural isolability for S and S∪G on the organisers' `engine_model.py`. Freeze one primary sensor contrast and one control contrast.
   - Reachability signatures for the 20 Chambers targets, from the authors' published ground-truth graph.
5. **Protocol.** `docs/protocol.md` fixes everything that must not change after seeing results:
   - endpoints and the β values;
   - independent units and outer recording folds;
   - held-out pairs and the support threshold m_min;
   - window settings and feature whitelists;
   - comparator family and selection rule;
   - placebo design, MDE rule and multiplicity;
   - seeds and the H5 tolerance δ.

   Commit it, then record the hash in decisions.md.
6. **Leakage tests.** These must pass before any model is fitted: no held-out recording or pair (either direction) may reach training, scaling, descriptor fitting or threshold selection.

### Phase 3: baselines and disagreement audit
- Chambers: raw sensor rows, scaler fitted on the reference recording, 5 contiguous time blocks for cross-fitting. LiU-ICE: causal 5 s windows with a 1 s stride, past-only features, scalers fitted on training data only, and per-run balancing. Details in `docs/protocol.md`.
- f0 and f1 are logistic regression and histogram gradient boosting, with matched budgets.
- Report disagreement counts, corrections and flips per pair, and the number of recordings per pair. Commit the eligible and held-out pair lists before any test recording is opened.
- Gate B fails if too few pairs reach m_min. In that case, analyse why and narrow the study rather than lower the threshold.

### Phase 4: analytical and synthetic validation
- Monte Carlo checks of the conditional-Gaussian ΔD identity and of Φ(−√(D/2)).
- Shrinkage risk R(n) against simulation.
- Synthetic worlds with K = 8, 12 and 16 classes, varying baseline separation, descriptor accuracy and the number of independent training worlds. They include a null group.

### Phase 5: gates on development data
- Shared features φ and gates B0–B3, G0, G1, G1+, G2, G2S, G3, G4 and G5.
- Placebos G3πI and G3πD, 25 permutations per block at the full 125-triple budget (D-030), drawn within support strata over observed unordered pairs (D-031).
- Apply the frozen comparator rule (D-008): the higher of G1+ and G2S on the inner folds, with ties going to G1+.

### Phase 6: primary comparison and shift
- Open the held-out pairs once. The primary contrast is G3 − C\*. Secondary contrasts G3 − G1+ and G3 − G2S use Holm correction.
- Learning curves over independent recordings.
- Learn-then-Test risk control on synthetic data only (D-010).
- H5 shift tests on LiU-ICE: leave magnitudes 0.85/1.15 out, and WLTP → FTP-75.

### Phase 7: SafeProcess 2027 competition
- Register interest with the organisers and confirm the rules and test format.
- Wrap the frozen system in the organisers' `DiagnosisSystem` interface:
  - detection uses the incumbent's nominal-versus-fault decision;
  - isolation returns the gated posterior over the four faults.
- Validate locally with leave-recording-out folds on the 41 training recordings, and run inside their Docker image.
- Write the two-page description and submit by 29 Apr 2027.

### Phase 8: workbench and TARP
- Single Streamlit app. It replays a held-out recording, compares the incumbent and fused models, shows the descriptors and the gate decision, and reveals labels only afterwards.
- Reproduce all results from a clean clone and run the code audit before the review.

### Phase 9: manuscript
- Figures and tables are generated only from `results/`.
- Every citation, licence and number is checked by both authors.
- Generative-AI use is declared as the journal requires (D-016).

## 5. Division of work

No fixed owners. Tasks run in the order of [tasklist.md](tasklist.md); whoever stops leaves the next task for the other. Each member reviews the other's results before a gate is marked passed.

## 6. Decision gates

| Gate | Question | If it fails |
|---|---|---|
| A | Labels viable, no leakage, identity probe passed? | Fix the data pipeline before going further |
| B | Enough eligible disagreement pairs? | Analyse the missing opportunity; narrow the scope |
| C | G3 beats C\* and both placebos on held-out pairs? | Drop the method claim; publish the benchmark analysis and the redundancy result |
| D | Risk claims backed by independent units? | Report physical risk empirically only |
| E | Replicated on the second benchmark, or limits stated? | Narrow the paper or redirect the venue |

Confirmatory data are never used to rescue a hypothesis. Negative results are kept.

## 7. Risks and responses

| Risk | Likelihood | Response |
|---|---|---|
| Too few disagreement pairs on Chambers | Medium | Gate B; report support honestly; synthetic study carries the method test |
| Recording identity leaks into class signal | Medium | Strength-shift split; identity probe |
| FDT residual generation infeasible with unknown parameters | Medium | Use structural isolability only; drop G4/G5 on LiU-ICE |
| Competition rules or data format change | Low–medium | Register early (week 11); keep the wrapper thin |
| Holiday weeks slip | High | Phase 4 is movable; the 29 Apr date is fixed, other dates can shift |
| TARP dates differ from the assumption | Medium | Confirm with the guide in week 1–2 (task 0.4); re-plan here |
| One member unavailable | Medium | Cross-review keeps both familiar with all code |

## 8. Ways of working

- Work in small commits. Each commit updates tasklist.md, and decisions.md when something was decided.
- Write tests first for splits, metrics, gates and descriptors. Everything must run on a CPU and be deterministic for a given seed.
- `history/` is read-only. New code lives in `src/micore_fuse/`, runs in `experiments/`, and outputs go to `results/`.
- Rules for coding assistants and contributors: [AGENTS.md](AGENTS.md).

## 9 December 2026 work session

| Priority | Deliverable | Evidence required |
|---|---|---|
| 1 | Verify and prepare both physical benchmark archives and the Chambers reference graph on CPU | Archives and extracted files match the committed manifests |
| 2 | Correct the Phase 5 development runner and verify the gate, threshold and placebo behavior | Regression tests for ties, pair separation and direction-preserving placebos |
| 3 | Run the full-grid development gates on Chambers and exploratory LiU-ICE | Saved run-averaged utility, corrections and negative flips, score cutoffs, achieved override rates and recording-level contrasts |
| 4 | Complete both placebo blocks and freeze the development-selected Chambers comparator | 25 refits per block, D-008 tie rule, saved penalties and cutoffs, and MDE check |
| 5 | Prepare the independent Chambers comparison | Team cross-check of data and opportunity gates; exclude both directions of the outer pair fold from all gate tuning and cutoff fitting; apply the development cutoffs to the locked recordings |

**Session checkpoint.** Both physical archives, their extracted file manifests and the Chambers ground-truth graph verified. The Phase 5 implementation and regression tests are on this branch. The full test suite passed 48 tests under Python 3.12.13, with the pinned numerical packages. The corrected full-grid development diagnostics for both benchmarks started with placebos disabled so gate output and cutoffs can be checked before running the 25-per-block refits.

**Existing evidence.** In the initial [Chambers sensitivity](results/phase5/development_chambers_budget25.json), the full-grid G3 utility was 0.17952 versus 0.18128 for G1+. The original [LiU-ICE full-grid run](results/phase5/development_liuice.json) gave G3 0.00132 versus G2S 0.00421, with a paired difference of −0.00290 [−0.00830, 0.00197]. These outputs predate D-031. For LiU-ICE, three class pairs account for 5,295 of 5,941 harmful revisions in the [disagreement audit](results/phase3/liuice_audit.json), so report pair-level opportunity alongside overall utility.

Use the committed V8.2 study and its amendments for this session. The V9 concept adds conditional-sensor evidence and auditable asymmetric decisions. Consider those as follow-on hypotheses after the V8.2 development comparison, with separate evaluation for new hypotheses. For LiU-ICE, check MSO feasibility separately before claiming G4/G5; the primary Phase 5 gate experiment uses the existing structural and statistical descriptors.

## Change log

| Date | Change |
|---|---|
| 2026-12-07 | Plan created from proposal V8.2; phases 0–1 complete; phase 2 started |
| 2026-12-07 | Phase 2 steps 1–3 done: environment, data manifests for Chambers and LiU-ICE, licences (D-019), column mapping (D-020) |
| 2026-12-07 | Structure done: Chambers signatures (D-021); LiU-ICE isolability for all sensor sets, contrasts proposed (D-022). Competition entry stays mandatory (D-005) |
| 2026-12-07 | Fixed task owners dropped: tasks run in order, whoever is next takes them. Protocol draft written (task 2.7); freeze (2.8) awaits review of D-022 and D-023 |
| 2026-12-07 | Protocol frozen (D-024, tag `protocol-v1`); D-022 and D-023 accepted; recording splits locked. Next: leakage tests (2.9), then baselines (phase 3) |
| 2026-12-07 | Phase 2 complete: leakage guards and tests (2.9), recording-identity probe passed (D-025). Next: phase 3 baselines and the support audit |
| 2026-12-07 | Audit before phase 3 (D-026): provenance and manifest checks in every script, LiU-ICE input whitelist, proposal and docs brought up to date |
| 2026-12-07 | Phase 3 done: baselines and audit on both benchmarks; Chambers has 54 eligible pairs (gate B criterion met); LiU-ICE f1 gives no net gain. Gate decision awaits cross-check (D-027) |
| 2026-12-08 | Phase 4 done: Gaussian identities, shrinkage risk and the synthetic world generator validated by Monte Carlo (D-028). Next: phase 5, gates on development data |
| 2026-12-08 | Audit before phase 5 (D-029): HGB now runs the protocol's fixed 200 iterations (early stopping had been on); phase 3 rerun, 52 eligible Chambers pairs, gate B criterion still met; docs brought up to date |
| 2026-12-09 | Reconciled the revised study plan with V8.2 and Amendment 4; added the Phase 5 work session and recorded implementation clarifications (D-031) |
