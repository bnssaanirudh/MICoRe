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
- Tennessee Eastman (published simulation benchmark, added by Amendment 10 for a risk certificate, D-043; seeds are the independent unit, Amendment 11, D-051),
- the SafeProcess 2027 competition (blind external test).

Synthetic worlds were used for theory checks (phase 4) and stay in the repository as internal checks only; paper evidence comes only from published datasets (D-042).

**Outcome so far (phases 0–6 done by 12 Dec 2026):** the main claim is not supported. G3 does not beat its frozen comparator on held-out pairs (D-036) and the learning-curve prediction is not significant (D-040), though both point the predicted way; only the structural block survives its placebo, and only descriptively. Gating roughly halves harm compared with always fusing (Chambers, D-042), and on Tennessee Eastman a run-harm certificate from 1,800 calibration runs holds on 1,800 test runs (D-044); those runs share 100 seeds across classes, so it was re-analysed with seeds as the unit and holds at α = 0.10 and 0.05 with half the fusion, not at 0.02 (D-050, D-051). The paper framing is open (task 6.10).

## 2. Deliverables and hard dates

| Deliverable | Due |
|---|---|
| Proposal V8.2 | 7 Dec 2026 (done) |
| Frozen protocol `docs/protocol.md` | 7 Dec 2026 (done, D-024; 10 dated amendments) |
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
| 3. Baselines and disagreement audit | 3–4 | 21 Dec–3 Jan | f0 and f1 on both benchmarks; disagreement-pair support | **A**, **B**: criteria met (D-029); cross-check by the other member pending (3.4) |
| 4. Analytical and synthetic validation | 5 | 4–10 Jan | Gaussian KL and Bayes-error identities; shrinkage-risk curve | done (D-028); internal check, not paper evidence (D-042) |
| 5. Gates on development data | 6–7 | 11–24 Jan | Full gate family and both placebos; comparator chosen by the frozen rule | done (D-031, D-033): C\* = G1+ (Chambers), G2S (LiU-ICE) |
| 6. Primary comparison, shift and risk | 8–10 | 25 Jan–14 Feb (done 12 Dec) | Held-out pair transfer; learning curves; H5 shift; Chambers empirical harm; TEP study and certificate | **C** no-go (D-040); **D** met on TEP (D-044; seed-level re-analysis D-051) |
| 7. Competition entry | 11–13, 20–21 | 15 Feb–7 Mar; 19 Apr–2 May | `DiagnosisSystem` in Docker; local FAR/TDR/FIA; submission | Submitted by 29 Apr |
| 8. Workbench and TARP | 14–18 | 8 Mar–11 Apr | Demo; reproducibility audit; TARP report and review | TARP passed |
| 9. Manuscript | 16–21 | 29 Mar–2 May | CEP-format paper from frozen results | **E** replication or transparent limits |

Weeks 3–4 fall over the holidays, so lighter progress there is expected. Phases 2–6 were finished in weeks 1–2, so the time freed goes to the paper (phase 9, started early with tasks 9.0 and 9.1) and an earlier start on the competition (phase 7).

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
- Shared features φ and gates B0–B3, G0, G1, G1+, G2, G2S, G3 (G4 and G5 dropped: no numerical residual generators, D-032).
- Placebos G3πI and G3πD, drawn within support strata; 25 permutations each under the full-grid tuning budget (Amendment 4, D-030).
- Apply the frozen comparator rule (D-008): the higher of G1+ and G2S on the inner folds, with ties going to G1+.

### Phase 6: primary comparison and shift
- Open the held-out pairs once. The primary contrast is G3 − C\*. Secondary contrasts G3 − G1+ and G3 − G2S use Holm correction.
- Learning curves over independent recordings.
- Learn-then-Test risk control on synthetic data (D-010); kept as an internal check only (D-042).
- H5 shift tests on LiU-ICE: leave magnitudes 0.85/1.15 out, and WLTP → FTP-75.
- Empirical harm on the 20 Chambers test recordings, with Clopper–Pearson intervals (D-042).
- Tennessee Eastman (Amendment 10): development on training runs 1–50, then T1 (G2 − G1+), T2 and Learn-then-Test on 1,800 calibration runs, checked on 1,800 test runs (D-043, D-044).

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
| C | G3 beats C\* and both placebos on held-out pairs? | Drop the method claim; publish the benchmark analysis and the redundancy result. **Failed** (D-040) |
| D | Risk claims backed by independent units? | Report physical risk empirically only. **Met on TEP** at α = 0.10 and 0.05 over 100 independent seeds (D-051; the run-level D-044 analysis is superseded); Chambers reported empirically (D-042) |
| E | Replicated on the second benchmark, or limits stated? | Narrow the paper or redirect the venue |

Confirmatory data are never used to rescue a hypothesis. Negative results are kept.

## 7. Risks and responses

| Risk | Likelihood | Response |
|---|---|---|
| Too few disagreement pairs on Chambers | Medium | Gate B; report support honestly (52 eligible pairs, criterion met) |
| A benchmark added after the main results looks like fishing | Medium | TEP pre-registered (Amendment 10) before any signal was read, run unchanged after a near-saturated development run, reported separately and disclosed (D-043, D-044) |
| The two members work from different designs | Medium | Task 0.5: reconcile the 11 Dec idea packet with the executed protocol before any new work |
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
| 2026-12-09 | Phase 5 development run done (D-030 amended the tuning budget to the full grid, D-031 results): physics lowers held-out log-loss but no gate beats the plug-in rule on utility; G4/G5 deferred to 5.6/5.7 |
| 2026-12-09 | G4/G5 dropped: MSO residual generators are not buildable from the released LiU-ICE model (D-032, Protocol Amendment 5); phase 5 complete |
| 2026-12-10 | Audit before phase 6 (D-033): placebo strata and LiU-ICE bootstrap strata fixed, phase 5 rerun; all gate results reproduce, only placebo numbers and LiU-ICE intervals moved |
| 2026-12-10 | Test set opened (D-034 Amendment 6 first, D-035 result): primary endpoint H1 not supported; bootstrap bug for single-recording classes found and fixed, development intervals recomputed |
| 2026-12-10 | Phase 6 complete: D-035 was the seen-pair estimand, held-out primary recomputed (D-036, H1 not supported); Amendments 7–9 (D-037–D-039) before H2, H5 and LTT runs; go/no-go C no-go for the headline claim (D-040), go/no-go D synthetic-only risk claims (D-041) |
| 2026-12-11 | No synthetic evidence in the paper (D-042); Chambers harm reported empirically; Tennessee Eastman added by Amendment 10 (D-043) for a risk certificate on published data; phase6_heldout made importable (the harm-script hang) |
| 2026-12-12 | TEP run as pre-registered (D-044): T1 null by identity of G2 and G1+; run-harm certificate holds on test at α = 0.10 and 0.05, 2.1 % realised at α = 0.02 |
| 2026-12-12 | Docs brought up to date: outcome summary, gate results, next tasks (6.10 framing, 0.5 sync with the other member, 9.0 source checks, 9.1 proposal note); phase 9 renumbered |
| 2026-12-17 | D-050: TEP runs sharing a simulationRun share one seed across classes; D-044 certificate not valid as stated; task 6.11 opened |
| 2026-12-17 | D-051 (Amendment 11): seed-level certificate holds at α = 0.10 (30 % eligible, test 4.0 %) and 0.05 (15 %, test 2.1 %), fails at 0.02 |
| 2026-12-17 | Audit (D-054): clean clone passes, 8 result files reproduce exactly, CI now runs on main with unit tests, seed-audit path bug fixed, manuscript bibliography fixes |
| 2026-12-20 | The other member reconciles PRs #1–#3 into PR #6: paper assets, acquisition engineering code (fixture-only qualification, D-055 to D-060), workbench, provisional competition adapter, TARP report draft |
| 2026-12-22 | PR #6 merged into main; other branches deleted, two kept as `archive/*` tags (D-061); workbench checked in a browser; paper framing approved by both members and acquisition extension frozen as future work (D-062) |
| 2026-12-23 | Paper 1 scope = Studies A and B (D-063): CEP candidate rewritten with full methods and result tables from `results/`; always-fuse utility trade-off stated; CI builds it with the Elsevier class |
