# Study protocol (frozen)

**Status: FROZEN on 2026-12-07** (git tag `protocol-v1`; file hash in [decisions.md](../decisions.md), D-024). Any change needs a new decision entry and a dated amendment at the bottom of this file. Development data may inform only the items marked *dev-selected*; held-out data inform nothing.

Method and notation: [proposal V8.2](../proposal/MICoRe_FUSE_Proposal_V8_2.pdf). Rationale for each choice: [decisions.md](../decisions.md).

## 0. Fixed numbers

| Item | Value |
|---|---|
| Primary benchmark | Causal Chambers `lt_interventions_standard_v1` |
| Exploratory benchmark | LiU-ICE 2027 training release, 41 recordings |
| Utility | U = C₊ − βH, β = 2 primary; β = 1 and 5 sensitivity |
| Support threshold | m_min = 20 disagreement events from at least 2 recordings (development data) |
| Held-out evaluation floor | a held-out pair is scored only with at least 10 test events from at least 2 recordings, otherwise NA |
| Pair folds | 5 |
| Tie margin for comparator | 10⁻³ |
| Shift tolerance δ (H5) | 0.02 |
| Planning MDE target | 0.02 |
| Bootstrap | 10,000 recording-clustered resamples, 95% percentile interval |
| Placebo permutations | 100 per block |
| Master seed | 20261207 |
| Learn-then-Test | α ∈ {0.10, 0.05, 0.02}, δ_LTT = 0.10, synthetic data only |

If fewer than 30 unordered pairs are eligible on Causal Chambers, gate B fails. The response is to analyse why and narrow the study, not to lower m_min.

## 1. Units, inputs and exclusions

- **Independent unit:** one complete recording (one CSV). Rows or windows inside a recording are never independent replicates.
- **Never an input:** file name, recording or run id, target id, intervention flag, configuration fields, manipulated actuator values (Chambers), fault magnitude, onset time, timestamp.
- **Labels** are used for training and evaluation only, never as features.
- **Raw data** stay in `data/raw/` and are never edited. Every run reads files listed in `data/manifests/` and checks their SHA-256 first.

## 2. Causal Chambers design

**Data.** 20 targets observed at two or more strengths (49 recordings of 1,000 rows). `uniform_reference` (10,000 rows) is used only to fit the feature scaler. The 9 `l_*` and `diode_vis_*` single-strength targets and the camera are not used.

**Sensor sets.** S = {ir_1, ir_2, ir_3, vis_1, vis_2, vis_3}. G = {angle_1, angle_2, current}. Features are the raw measured values (no windows: rows are independent draws given the intervention), standardised with the reference recording.

**Classes.** The 20 targets (strengths merged). There is no nominal class.

**Outer split (one fixed split).** Development = weaker strengths: for 2-strength targets, `mid`; for 3-strength targets, `weak` and `mid` (29 recordings). Test = the strongest strength of each target (20 recordings). This is a magnitude shift and is reported as one.

**Cross-fitting inside development.** Rows of each development recording are cut into 5 contiguous time blocks (by timestamp). Out-of-fold predictions of f₀ and f₁ for a block come from models trained on the other 4 blocks of all development recordings. Reason: most classes have a single development recording, so recording-level folds would delete the class. The residual risk (shared recording drift) is measured by the recording-identity probe (gate A, section 9) and stated as a limitation.

**Classifiers.** f₀ on S, f₁ on S∪G. Two model families with matched budgets:
- multinomial logistic regression, L2 penalty C ∈ {0.01, 0.1, 1, 10};
- histogram gradient boosting, max_depth ∈ {3, 5}, learning rate 0.1, 200 iterations.

*Dev-selected:* the family with the higher mean development macro-F1 of f₁ over the 5 time blocks is the primary family, and f₀ uses the same family. The other family is a secondary analysis. Hyperparameters are chosen by the same blocked cross-validation.

**Descriptors** (training recordings only, per proposal section 6.3):
- Structural: ΔI_ij and I_ij(S) from `results/structure/chambers_signatures.json` (D-021).
- Statistical: ΔD̂_ji and D̂_ji(S) from class-conditional Gaussians with a shared Ledoit–Wolf covariance, fitted on the standardised raw values of development rows.
- Support: log(1+n_ij), number of contributing recordings, reliability flag r_G = 1 when all of G's values lie inside the development 0.5–99.5 percentile range.

## 3. LiU-ICE design (exploratory)

**Sensor sets (D-022, to be accepted at freeze).** Incumbent S₀ = {y_p_ic, y_p_im, y_W_af, y_omega_e, y_alpha_th, y_u_wg, y_wfc}. Added group G = {y_T_ic}. Control contrast: adding {y_T_amb, y_p_amb} on top of S₀ ∪ G changes no isolability. CSV names follow D-020.

**Classes.** 5: nominal, f_pic, f_pim, f_waf, f_iml. FTP-75 has no f_iml.

**Labels from onset.** Onset times come from `ftp75city2_fault_time.txt`. For WLTP no file exists and the organisers state about 120 s; the pic_085 recording confirms the step between 120 and 125 s. Rule for WLTP: windows ending at or before 120 s are pre-onset (nominal); windows starting at or after 135 s are fault; windows between are dropped. For FTP-75 the same rule applies with the file's onset instead of 120 s and 135 s replaced by onset + 15 s. Pre-onset windows of faulty recordings belong to their own recording and never count as separate nominal recordings.

**Windows.** Causal 5 s windows (100 samples at 20 Hz), stride 1 s, no padding, first window ends at 5 s. Per signal: mean, standard deviation, least-squares slope, last value. Scalers are fitted on training windows only. Per-recording balanced sample weights. Window settings may change only on development data.

**Primary split.** 5 grouped folds over recordings. Within each class, recordings are ordered by (cycle, magnitude), shuffled with the `liuice_folds` seed stream, and dealt to folds round-robin starting at fold 0 and continuing the offset across classes. Every training set must contain every class; if not, the draw is repeated with the next seed in the stream.

**Shift studies (H5, reported separately).**
- Leave-magnitude-out: train on 0.90, 0.95, 1.05, 1.10 (both cycles) plus all nominal and leak recordings; test on 0.85 and 1.15 and their pre-onset windows.
- Leave-cycle-out: train on WLTP, test on FTP-75.

**Classifiers and gates** as in section 2, with the same families and rules. Pair-level transfer has only 10 class pairs and is descriptive. The pair-level mixed model for RQ2 is not fitted on LiU-ICE.

## 4. Disagreement events, support audit and pair folds

- **Event:** a row (Chambers) or window (LiU-ICE) where i = argmax p₀ differs from j = argmax p₁. Outcome: correction if j = Y and i ≠ Y; flip if i = Y and j ≠ Y; neutral otherwise.
- **Support audit** (development out-of-fold predictions only). Pair {i, j} is eligible if events of either direction number at least m_min and come from at least 2 recordings. Report counts of recordings, events and eligible pairs per benchmark.
- **Pair folds.** Eligible unordered pairs are split into 5 folds by the `pair_folds` seed stream, stratified by structural status (gained, never isolable, otherwise). In a fold, both directions of every held-out pair are removed from gate training, penalty tuning, threshold selection and descriptor regression.
- **Gate scoring.** Each event is scored by the gate trained with the pair's fold held out. Results are pooled across the 5 pair folds.

## 5. Gate fitting

- **Family:** B0, B1, B2, B3, G0, G1, G1+, G2, G2S, G3, G3πI, G3πD, G4, G5 and the Oracle, exactly as in proposal section 6.4. G4 and G5 apply to LiU-ICE only.
- **Shared features φ:** the proposal's list, clipped to [0.001, 0.999] on the probability scale, built from cross-fitted posteriors.
- **Tuning:** ridge penalties on three groups (class effects, descriptor effects, pair effects), each from {0.01, 0.1, 1, 10, 100}. Every gate gets the same budget of 25 random draws from the grid (stream `gate_tuning`), scored by multinomial log-loss on inner held-out pair folds of the development events.
- **Common override rate (dev-selected).** r\* is the override rate of gate B3 at its development-optimal threshold on the inner held-out pair folds. Every gate's threshold λ is then set so that its development override rate equals r\*. Test labels are never used to set a threshold.
- **Comparator rule (D-008).** C\* is the better of G1+ and G2S by mean development utility (β = 2) over the inner held-out pair folds. A difference below 10⁻³ goes to G1+. Recorded in `results/` before any test recording is opened.

## 6. Estimands and analysis

**Per-recording utility.** For test recording r with T_r eligible rows or windows,
U_r(gate) = T_r⁻¹ Σ_t A_rt (1{j=Y, i≠Y} − β·1{i=Y, j≠Y}),
restricted to events whose pair is held out and meets the evaluation floor. Run-averaged utility is the mean of U_r over test recordings.

**Primary endpoint (RQ3, H1).** Mean over the 20 Chambers test recordings of U_r(G3) − U_r(C\*), β = 2. Supported if the 95% bootstrap interval excludes 0 and the MDE is at most 0.02. If the MDE exceeds 0.02 the result is reported as an estimate with its interval, not as superiority.

**Secondary endpoints.** G3 − G1+ and G3 − G2S, Holm-corrected as one family. G3 − G3πI and G3 − G3πD, Holm-corrected as one family. Learning-curve contrast (H2). In-distribution utility on held-out recordings. G4 versus G5. H5 shift contrasts. Negative-flip rate, override rate, macro-F1, calibration error, latency and the native LiU-ICE metrics (FAR, TDR, FIA).

**Learning curves.**
- Chambers: vary the number of training pairs that share a class with the held-out pair, using 0, 1, 2 and all available.
- LiU-ICE: vary the number of training recordings per class (1, 2, 4, 8, all) in grouped folds.
- Synthetic: vary the number of independent worlds.

**Intervals.** Recording-clustered bootstrap, stratified by class where a class has several recordings. The pair-level mixed model for RQ2 has crossed random effects for the two classes of each pair; correlation tests across pairs are not used.

**MDE.** From development folds only, s_d is the standard deviation of per-recording utility differences G3 − C\*. MDE = 2.80 · s_d / √R with R = 20.

**H5.** For each shift study, δ̂ = (in-distribution G3 − C\* utility) − (shifted G3 − C\* utility). Pass if δ̂ ≤ δ = 0.02. Exploratory.

## 7. Placebos

G3πI permutes the structural block across pairs; G3πD permutes the statistical block. Permutations are drawn within strata of the support block (quartiles of n_ij, crossed with r_G), 100 per block (stream `placebo`). Each permutation refits the gate with the identical procedure. A randomisation p-value is reported only if pair-label exchangeability under the null is argued in the results.

## 8. Synthetic study and risk certificates

- Gaussian classes with shared covariance, K ∈ {8, 12, 16}, X_G = B·X_S + η_Y + ε, null group η_j = η_i included.
- Independent worlds for training n_W ∈ {5, 10, 20, 40}; descriptor noise ∈ {none, 0.5σ, 1σ}; 200 replications per cell. Analytical ΔD and Bayes error Φ(−√(D/2)) are checked against Monte Carlo before any gate is evaluated.
- Learn-then-Test: fixed-sequence testing on a nested threshold grid fixed on development worlds. Binary run harm uses the exact binomial tail; bounded run-averaged loss uses the Hoeffding p-value. 300 calibration runs per setting. Physical data get no formal certificate (D-010).

## 9. Gates and the leakage tests that must pass before any model is fitted

**Gate A (no leakage, labels viable).**
1. No test recording appears in training, scaling, descriptor fitting, penalty tuning or threshold selection of f₀, f₁ or any gate.
2. A held-out pair, in both directions, is absent from gate training, tuning, thresholds and the descriptor regression.
3. Scalers and Ledoit–Wolf covariances use training rows only (checked by refitting on a shuffled test set and comparing hashes of the fitted artefacts).
4. Pre-onset windows are not counted as separate nominal recordings.
5. **Recording-identity probe.** On Chambers, train a classifier on non-physical features to separate (a) the two halves of `uniform_reference` and (b) two recordings of the same target. Probe accuracy above 0.60 is flagged as drift; the result and its consequence are written to decisions.md.

**Gates B to E** as in `plan.md` section 6.

## 10. Reproducibility

- All randomness comes from `numpy.random.SeedSequence(20261207)` with spawn keys derived from stream names: `liuice_folds`, `pair_folds`, `gate_tuning`, `placebo`, `bootstrap`, `synthetic`.
- CPU only. Python 3.12 with the versions in `requirements-lock.txt`. A result file records the git commit, the protocol hash and the manifest hashes it used.
- Everything under `results/` is generated by scripts in `experiments/`; nothing is edited by hand.

## 11. Resolved at freeze

D-022 and D-023 were accepted on 2026-12-07. Recording splits are locked in `results/protocol/splits.json` (generated by `experiments/lock_splits.py`). The held-out pair list follows from the support audit on development data and is committed before any test recording is opened. The first run after the freeze executes only that audit; its outcome may trigger gate B but may not change this protocol.

## Amendments

1. 2026-12-07 (D-025): the recording-identity probe draws its seed from the named stream `identity_probe`, added to the list in section 10. No other change.
2. 2026-12-07 (D-026): clarifications that match the locked splits exactly. LiU-ICE recordings within a class are put in file-name order before the seeded shuffle, and classes are taken in alphabetical order (f_iml, f_pic, f_pim, f_waf, nominal). `results/protocol/splits.json` carries no provenance block, because its SHA-256 is recorded in D-024; every other result file does. Input whitelists for both benchmarks are in `micore_fuse.leakage`. No change to any split, threshold or endpoint.
3. 2026-12-08 (D-028): the descriptor noise levels in section 8 are multiples of the standard deviation of the true ΔD across the pairs of a world (noisy descriptor = max(ΔD + c·sd·N(0,1), 0), c ∈ {0, 0.5, 1}). Synthetic randomness uses children of the stream `synthetic` (one per task). No change to any grid, threshold or endpoint.
4. 2026-12-09 (D-030): the gate tuning budget in section 6 is every one of the 125 penalty triples (not 25 random draws), the same for all gates, scored by multinomial log-loss on the inner held-out pair folds, ties to the first triple in grid order (class, descriptor, pair, each ascending). Reason: on development data the 25-draw budget changed a gate's held-out log-loss by up to 0.07 (G3: 0.628 on 25 draws, 0.557 on the full grid), which is larger than the gaps being compared. The full grid is also cheap on the test run, which has no placebos. Placebo permutations are reduced from 100 to 25 per block because each permutation refit costs five times as much; the placebo procedure is otherwise unchanged. The 25-draw results (100 permutations) stay in `results/phase5/development_chambers_budget25.json` as a sensitivity analysis. No test recording had been opened when this was decided. No change to any split, threshold, endpoint or the comparator rule.
5. 2026-12-09 (D-032): gates G4 and G5 (section 6 family) are dropped, because the residual generators they need cannot be built from the released LiU-ICE model (no parameter values, no bodies for its 22 look-up functions). The family is B0, B1, B2, B3, G0, G1, G1+, G2, G2S, G3, G3πI, G3πD and the Oracle. The secondary endpoint "G4 versus G5" is dropped with them. No other change.
6. 2026-12-10 (D-034): the secondary-endpoint p-value for Holm correction (section 6) is defined before any test recording is opened: a two-sided bootstrap p-value on the same recording-resampled distribution used for the 95% interval (recordings resampled within class, 10,000 draws, stream `bootstrap`), p = min(1, 2 * min(share of draws <= 0, share of draws >= 0)). Holm step-down at alpha = 0.05 within each stated family of two: {G3-G1+, G3-G2S} and {G3-G3piI, G3-G3piD}. The test-set placebo permutations (G3piI, G3piD) use 25 permutations each (the development budget, Amendment 4), stream `placebo`, scored against the test recordings exactly as G3 is. No change to any split, threshold, endpoint or the comparator rule.
7. 2026-12-10 (D-037): Chambers learning curve (H2), fixed before it is run. For each of the 52 eligible pairs p = {a, b}, the gate is trained on all development events except both directions of p and except the development pairs that share class a or b with p, of which k are kept, k ∈ {0, 1, 2, all}; every other pair is kept. For k = 1 and 2 the kept pairs are drawn uniformly, 5 draws per pair (stream `learning_curve`), and per-recording utilities are averaged over draws. Gates G3, G1+ (= C\*) and G2S use the frozen development penalties; each fitted gate scores the test events of p; the common override rate r\* is applied to the pooled scores of all 52 pairs. The H2 contrast is (G3 − C\*) at k = 0 minus (G3 − C\*) at k = all, per test recording, with the recording-clustered bootstrap; H2 is supported if its 95% interval lies above 0. No change to any split, threshold, endpoint or the comparator rule.
8. 2026-12-10 (D-038): H5 shift studies (section 3), implementation fixed before they are run. f₀ and f₁: family and hyperparameters chosen by the section 2 rule on the training recordings of the study, cross-fitted over the locked LiU-ICE folds restricted to those recordings (which also gives the out-of-fold training events), then refitted on all training recordings to predict the test recordings. One statistical descriptor table and one G reliability range, fitted on all training windows. Gates G3 and C\* (= G2S by the development rule) use the frozen LiU-ICE development penalties and override rate r\*, and score each test event with its pair fold held out (the development pair folds). The in-distribution value in δ̂ is the phase 5 development G3 − C\* (−0.0029). No change to any split, threshold, endpoint or the comparator rule.
9. 2026-12-10 (D-039): Learn-then-Test on synthetic worlds (section 8), fixed before it is run. Grid K ∈ {8, 12, 16} × baseline separation d_S ∈ {0.5, 2, 8} × descriptor noise c ∈ {0, 0.5, 1}, mean ΔD 1.5, 200 independent worlds per cell, randomness from child 4 of the stream `synthetic`. A run is one class drawn uniformly with 50 i.i.d. samples (the run horizon). Per world: 200 development runs (every class covered); f₀, f₁ = LDA on X_S and X_S ∪ X_G, cross-fitted over 5 groups of development runs for the development events and refitted on all development runs for calibration and test; one gate with the G2S design (class, pair and statistical block [noisy ΔD, D_S]) at fixed penalties (1, 1, 1), scored with β = 2. The nested threshold grid is the 20 upper quantiles (5 %, 10 %, …, 100 % accepted) of the gate's development scores, tested from conservative to permissive. 300 calibration runs; binary run harm (any negative flip in the run) uses the exact binomial tail, run-averaged loss (negative flips / 50) the Hoeffding p-value; fixed-sequence testing at δ_LTT = 0.10 for each α ∈ {0.10, 0.05, 0.02}; no qualifying threshold keeps the incumbent. Validity is checked on 2,000 fresh test runs per world: the share of worlds whose realised risk exceeds α must not exceed δ_LTT beyond Monte Carlo error. No physical certificate (D-010). No change to any split, threshold, endpoint or the comparator rule.
10. 2026-12-11 (D-043): **Tennessee Eastman benchmark added, fixed before any TEP signal value is looked at.** Disclosure: added after every Chambers and LiU-ICE test result was seen, because those benchmarks have too few independent recordings for a risk certificate (D-010) and synthetic evidence is excluded from the paper (D-042). The Chambers and LiU-ICE protocol, endpoints and conclusions (D-040) are unchanged; TEP results are reported as a separate pre-registered study, not pooled with them.
    - **Data.** Rieth, Amsel, Tran, Cook, Harvard Dataverse V1, 2017, doi:10.7910/DVN/6C3JR1 (public-domain dedication); the four `.RData` files in `data/manifests/tep_rieth2017.json`, MD5-checked against the Dataverse API, converted losslessly to float32 by `experiments/convert_tep.R`. Before this amendment only the index columns of the two fault-free files (faultNumber, simulationRun, sample) were inspected, to confirm the layout.
    - **Unit.** One simulation run (faultNumber, simulationRun). Never an input: faultNumber, simulationRun, sample.
    - **Classes.** Normal (0) and faults 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20 (18 classes). Faults 3, 9 and 15 are excluded, as is common practice, because they produce no detectable change in mean or variance.
    - **Sensor sets.** S = xmeas_1–22 (continuous process measurements) and xmv_1–11 (manipulated variables). G = xmeas_23–41 (the 19 composition-analyser outputs, sampled every 6 or 15 minutes with dead time). The question is when to fuse the slow, delayed analysers.
    - **Windows.** As LiU-ICE (section 3): causal windows of 20 samples (1 h at 3 min), stride 5 (15 min), per signal mean, standard deviation, least-squares slope and last value. Onset is sample 20 (training files) or 160 (testing files). Windows ending at or before onset are nominal and stay with their run; windows starting at or after onset carry the run's fault; windows straddling onset are dropped. Normal runs are nominal throughout.
    - **Development.** Training files, simulationRun 1–50 of every class (900 runs). 5 grouped folds over runs, dealt within class in run order after a shuffle by stream `tep`. Scaler, families, hyperparameters and primary family by the section 2 rule; out-of-fold f₀/f₁ give the development events. Support audit and 5 pair folds as section 4; with no structural status, pair folds are stratified by support quartile only.
    - **Gates.** B0, B1, B2, B3, G0, G1, G1+, G2, G2πD and the Oracle. G2S, G3 and G3πI are not fitted: no published structural model of TEP gives isolability under S and S∪G. Tuning on the full 125-triple grid (Amendment 4), r\* from B3 as section 5. The comparator is G1+ (the only candidate of the D-008 rule that can be fitted).
    - **Calibration and test.** Testing files only, opened once after the development results are committed: simulationRun 101–200 of every class are calibration runs (1,800), simulationRun 1–100 are test runs (1,800). f₀/f₁ are refitted on all development runs; every gate scores calibration and test events with the event's pair fold held out (held-out-pair estimand, D-036); per-run utility as section 6.
    - **Endpoints (TEP family).** T1: mean over test runs of U_r(G2) − U_r(G1+), β = 2, 10,000 run-clustered bootstrap draws resampled within class (stream `bootstrap`); supported if the 95% interval excludes 0 and the development MDE (2.80 · s_d / √1800) is at most 0.02. T2: G2 − G2πD (25 permutations, Amendment 4) and G2 − B3, Holm as one family of two. Descriptive: B1, B3, Oracle, negative-flip rate, override rate, macro-F1 of f₀ and f₁.
    - **Risk certificate (replaces the synthetic Learn-then-Test in the paper).** For G1+ and for G2 separately: the nested grid is the 20 upper quantiles (5 %, …, 100 % accepted) of the gate's development scores, tested from conservative to permissive. Run harm = any accepted negative flip in a run (exact binomial p-value); run loss = accepted negative flips / scored windows (Hoeffding p-value); fixed-sequence testing on the 1,800 calibration runs at δ_LTT = 0.10 for α ∈ {0.10, 0.05, 0.02}; no qualifying threshold keeps the incumbent. The certified threshold is then applied to the 1,800 test runs, reporting realised run harm with a Clopper–Pearson 95% interval and run-averaged utility. Exchangeability of runs is argued from independent simulation seeds; the certificate holds for this simulator and fault set only.
    No change to any Chambers or LiU-ICE split, threshold, endpoint or the comparator rule.
11. 2026-12-17 (D-051): **TEP risk certificate re-analysed with seeds as the independent unit, fixed before it is run.** Reason: D-050 found that runs sharing a simulationRun share one random seed across all classes, so the 1,800 calibration runs of Amendment 10 are 100 independent seeds × 18 classes and the exact-binomial certificate does not hold as stated. Development, f₀/f₁, gate penalties, r\*, pair folds and the nested threshold grid are exactly those of Amendment 10 (`results/tep/development.json`, `experiments/tep_test.py` at d29a321); nothing is retuned.
    - **Unit.** One seed s (simulationRun): its 18 runs, one per class. Calibration seeds 101–200, test seeds 1–100.
    - **Loss.** L_s(t) = share of the seed's 18 runs with at least one accepted negative flip at threshold t (run harm of Amendment 10, averaged over classes with equal weight). L_s ∈ [0, 1], independent across seeds; its mean is the same estimand as Amendment 10 (expected run harm with a balanced class mix).
    - **Certificate.** For G1+ and G2, the same 20-quantile nested grid tested conservative to permissive, fixed sequence at δ = 0.10, α ∈ {0.10, 0.05, 0.02}. P-value for the null E[L_s] ≥ α: Hoeffding–Bentkus, p = min(exp(−n·h(min(L̄, α), α)), e·P(Binomial(n, α) ≤ ⌈n·L̄⌉)), h(a, b) = a·log(a/b) + (1 − a)·log((1 − a)/(1 − b)), n = 100 (Angelopoulos et al., Learn then Test). Run loss is not re-analysed (vacuous in D-044).
    - **Test.** At each certified threshold: mean over the 100 test seeds of L_s with a 95% percentile interval from 10,000 bootstrap draws of seeds (stream `bootstrap`). Also, for reference, the same seed-level interval at the Amendment 10 thresholds. Self-check: the run-level counts must reproduce `results/tep/test.json` (calibration runs with harm per threshold, test runs with harm at each certified threshold).
    - **Decision rule (user, 17 Dec).** The paper keeps a formal TEP risk claim only for the α levels certified here. If neither α = 0.10 nor α = 0.05 is certified, the certificate is dropped and TEP run harm is reported as empirical numbers with seed-level intervals, as for Chambers. Output `results/tep/seed_ltt.json`.
12. 2026-12-29 (D-082): **Secondary analyses of section 6 that were never carried out, rules fixed before they are run.** Disclosure: every Chambers, LiU-ICE and TEP result was already known, so these are late, descriptive completions of listed items. They cannot change the primary result, and none is tested for significance.
    - **Classifier calibration.** Both families, f₀ and f₁: macro-F1, top-label expected calibration error (15 equal-width confidence bins), multiclass Brier score (sum over classes) and log loss (probabilities clipped at 10⁻¹⁵), on Chambers development (blocked), Chambers test and LiU-ICE (grouped folds, equal weight per recording). No recalibration.
    - **Non-selected family (logistic regression) on Chambers.** The section 4 support audit, pair folds, Amendment 4 tuning, r\* and the comparator rule are repeated on this family's own development events; the held-out-pair estimand of section 6 is then computed on the 20 test recordings. The solver is run to convergence (tolerance 10⁻⁷), because the default tolerance made this family depend on the machine (D-079). Reported at the matched rate, and with the floor and development-fixed threshold together (D-079).
    - **LiU-ICE shift studies.** Amendment 8 accepted the top r\* of the test batch. Reported again with the floor, with the development-fixed threshold, and with both. B1 and B3 are added for harm counts.
    - **Native LiU-ICE metrics, per window.** Detection is a non-nominal arg max. FAR = detected share of fault-free windows; TDR = detected share of fault windows; FIA = mean probability of the true fault over detected fault windows, the four fault probabilities renormalised to sum to 1; score = ((1 − FAR) + TDR + FIA) / 3. The dropped onset windows stay dropped. For f₀, f₁ and the gated diagnosis (posterior of f₁ where the update is accepted, of f₀ otherwise), in grouped folds and in both shift studies. This is not the organisers' evaluator.
    - **LiU-ICE recording-count curve.** f₀, f₁, the descriptor tables and the penalties stay as in development. For each recording fold and pair fold, the gate is trained on events from other recording folds and other pair folds, keeping n recordings per class, n ∈ {1, 2, 4, 8, all} (all available if a class has fewer; 5 random draws for n ≠ all, stream `learning_curve_liuice`), and r\* is applied to the pooled scores. Gates G3, G2S (the LiU-ICE comparator) and G1+.
    - **Not carried out.** The RQ2 mixed model (proposed drop, task 11.2) and latency (section 6 does not define it, and D-081 P3 asks for an agreed timing protocol).
    - **Self-checks.** The same code must first reproduce the frozen Chambers and LiU-ICE development utilities, the frozen held-out Chambers utilities and the frozen shift-study utilities. Output `results/phase6/protocol_completion.json`.
    No change to any split, threshold, endpoint, comparator or earlier result.
