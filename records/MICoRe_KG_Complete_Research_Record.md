# MICoRe-KG — Consolidated Research History, Results and Notebook Provenance

**Audit date:** 12 October 2026  
**Paper:** *Knowledge-Guided Causal Residual Alignment for Intervention-Localizable Representations under Heterogeneous Perturbations*  
**Target:** *Knowledge-Based Systems*, Elsevier  
**Primary reconstructed sources:** uploaded 21-page `manuscript(2).pdf`, 3-page `supplementary_diagnostics(2).pdf`, uploaded Overleaf ZIP (contains a revised 23-page paper), previously accessible ChatGPT Library notebooks, prior provenance audit, and repository README `https://github.com/bnssaanirudh/MICoRe`.

## 1. Most important provenance finding

Historical **reported ten-seed publication metrics** are present as aggregate manuscript tables and 10 per-seed MICoRe-KG rows in the supplement. Original ten-seed model checkpoints, all method-specific per-seed rows, per-sample predictions and execution logs **were not located**. The recovered KBS publication master notebook contains a single-seed execution with `PUBLICATION_RUN=False`, `SEEDS=[11]`, `N_PER_ENV=96`, `CONTROL_EPOCHS=8`, `ROUND_EPOCHS=4`, `ROUNDS=2`. Its support AUPRC of approximately 0.9256 **cannot be used as proof** for the manuscript's ten-seed 1600-samples/environment benchmark.

All extracted tables here are either (a) *transcribed manuscript/supplementary values*, or (b) *saved HTML display results from an executed notebook*. They are labeled as such. No training was rerun in preparing this archive.

## 2. Research version history and honest results

### Stage A — Original MICoRe learned-graph formulation

Notebook: `MICoRe_full_experiment_suite_executed.ipynb`, CPU, single-seed quick run, `FULL_RUN=False`, `SEEDS=[11]`, `N_SAMPLES=1800`, `EPOCHS=18`. VAE MCC 0.4214, iVAE 0.4862, MICoRe 0.3922, MICoRe-noMI 0.4392, MICoRe-noDAG 0.3902 and MICoRe-noEnvEncoder 0.4032. All MICoRe variants reported graph F1 0 on this quick test. Original MICoRe intervention F1 0.667, noMI 0, noDAG 0.333, noEnvEncoder 0.333. A legacy self-dependence/adjacency reporting inconsistency was reproduced and corrected with a single convention `A[child,parent]=1`; an oracle graph diagnostic still failed (graph F1 0). This stage did **not** establish stable graph recovery.

### Stage B — MICoRe-H

Notebook `MICoRe_H_research_notebook_executed.ipynb`, CPU quick run, `FULL_RUN=False`, one seed, `N_SAMPLES=1600`, `EPOCHS=20`. MICoRe-H MCC 0.5632, support AUROC 0.6527, support AUPRC 0.2173 and strength correlation -0.0634. EnvLevel-MICoRe support AUPRC 0.3045, VAE MCC 0.6287, iVAE MCC 0.4212. Readiness gates for MICoRe-H MCC, support F1, graph F1 and support superiority failed. Multi-seed, compliance and other expensive sweeps were skipped.

### Stage C — CIR oracle-first experiment

Notebook `MICoRe_CIR_oracle_first_executed.ipynb`, CPU quick run, `FULL_RUN=False`, seed 11, control mechanisms learned with oracle graph/latent information. AUPRC: environment-level residual baseline 0.6801, sample-residual surprise 0.9838, MICoRe-CIR 0.9962. CIR AUROC 0.9990, strength correlation 0.9854, strength RMSE 0.1735. This establishes only that **the residual inference subproblem is comparatively easy with the correct causal coordinates**. It does not establish high-dimensional latent recovery. The full compliance/strength sweeps were skipped.

### Stage D — Definitive v2, mixed learned graph approach

Notebook `MICoRe_FINAL_definitive_v2_executed.ipynb`, quick single seed, `FULL_RUN=False`, `N=2400`, representation epochs 30, CIR-AE epochs 38, mechanism epochs 70. Oracle-Z + oracle-A AUPRC 0.99246. With oracle-A, VAE 0.43992; iVAE 0.19551; ControlAE 0.27393; CIR-Aware-AE 0.40776. With learned-A-CIR, VAE 0.44468; iVAE 0.53155; ControlAE 0.31040; CIR-Aware-AE 0.25067. The best integrated quick iVAE reached graph F1 0.857, support AUPRC 0.5315 and IRA 0.7595, but this was *single-seed* and not stable evidence. Full multi-seed/sweeps were skipped.

### Stage E — MICoRe-RS residual-separable representation

Notebook `MICoRe_RS_residual_separable_representation_executed.ipynb`, CPU quick test, `FULL_RUN=False`, `N=2200`, baseline 24 epochs, RS-control 30, RS-joint 42, mechanisms 65. MICoRe-RS MCC 0.3080, oracle-graph AUPRC 0.1852, direct AUPRC 0.2124, IRA 0.1636, integrated learned-graph AUPRC 0.1867, graph F1 0, SHD 8. All nine readiness gates failed. This negative attempt should be maintained in the research record rather than presented as a successful method.

### Stage F — MICoRe-ARM verified and five-seed tests

Notebooks `MICoRe_ARM_FINAL_verified_executed.ipynb` (single-seed check) and `MICoRe_ARM_5seed_validation_executed.ipynb` (actual saved five-seed loops despite `FULL_RUN=False` global config). The verified single-seed run: MICoRe-ARM MCC 0.9006, AUPRC 0.9185, AUROC 0.9689, IRA 0.9421 versus ControlAE AUPRC 0.3326. Five seeds 11,23,37,41,53: **representation** MCC 0.7038±0.0611, support AUROC 0.9440±0.0400, AUPRC 0.7019±0.2036, strength correlation 0.8524±0.1905, IRA 0.7741±0.1548. **Integrated learned-graph** AUPRC 0.6840±0.2731, IRA 0.7278±0.2653, graph F1 0.0±0.0, SHD 3.6±1.14. Learned graph recovery was the major failure and prompted the knowledge-guided supplied-graph formulation.

### Stage G — KBS anchor-only formulation and KBS advanced diagnostics

Notebooks `MICoRe_KBS_anchor_final_executed.ipynb` and `MICoRe_KBS_ADVANCED_executed.ipynb`, three seeds 11,23,37 and 320 samples/environment. Main three-seed **all-regime** support AUPRC 0.94456±0.03032; anchor AUPRC 0.96005±0.02838; transfer AUPRC 0.93496±0.02218; MCC 0.90041±0.02621; IRA 0.96713±0.01420, transfer IRA 0.96620±0.01519; anchor assignment accuracy 1.0. Those are earlier *small-scale* results, not the final publication endpoint. Advanced notebook saved Student-t/Gaussian comparison, few-shot support counts 16/32/64/128, counterfactual checks and anchor-diversity diagnostics. It also documented that observation-space counterfactual correction was **not consistently improved** in this phase. It must not be described as fully unseen-environment adaptation because representation leakage had not been eliminated.

### Stage H — Publication master and publication manuscript

`MICoRe_KBS_PUBLICATION_MASTER_executed.ipynb`: 29/29 code cells contain saved execution counts, zero saved errors, but smoke mode (`PUBLICATION_RUN=False`), single seed 11, 96 samples/environment. Main AUPRC 0.925611; MCC 0.847054; IRA 0.931159; ECE 0.157223. The notebook printed that Sachs input files were absent. Its readiness table marks ten publication seeds, robust/sensitivity ten-seed studies, graph study and Sachs not complete. Some quick-gate conditions pass, but ECE <= 0.12 fails.

The separately provided manuscript reports **ten publication seeds** on d=4 nonlinear SCM with observations of dimension 16, 1600 samples/environment, a control environment, four hidden-target diverse anchors and four non-anchor environments per seed. Reported MICoRe-KG AUPRC 0.559±0.210, MCC 0.811±0.074, IRA 0.602±0.213. This is **printed evidence, not a recovered raw reproduction**.

## 3. Final method and assumptions

- Data: latent variables follow an additive acyclic SCM `Z_i=f_i(Z_Pa(i))+epsilon_i`, while high-dimensional `X=g(Z)` is observed.
- Heterogeneous intervention effect `epsilon_ni=epsilon_ni^(0)+S_ni R_ni`, where `S` is per-sample, per-mechanism response support and `R` is signed effect.
- Input: observations, environment labels and **supplied DAG**, but not latent Z, true intervention support/effect or anchor target identities.
- Mechanism residuals: `epsilon_hat_i=Z_hat_i-f_hat_i(Z_hat_Pa(i))`. The graph constrains allowable parents.
- Anchor panel: each anchor has one dominant hidden mechanism, and dominant mechanisms are distinct; assignment uses shift matrix and maximum-weight matching with alternated representation training.
- CIR: anchored two-component control/responder residual mixture; posterior responsibility gamma estimates support; posterior mean intervention effect estimates effect strength.
- IRA: fraction of actually intervened synthetic samples where the top posterior-scoring mechanism belongs to the sample's true intervention-support set.
- R-CIR: optional Student-t/heavy-tail mixture variant; not the default.
- Three theory propositions are **conditional**: residual-support invariance under componentwise affine CRL equivalence, unique matching under strict anchor separation and exact residual de-intervention under perfect SCM/effect recovery. They do not imply general nonlinear identifiability.

## 4. Publication primary comparison, reported aggregate numbers

See CSV `05_Reported_Manuscript_Tables/reported_baseline_metrics.csv` for all six methods and their MCC, AUPRC, non-anchor AUPRC, IRA, strength correlation and ECE. **Reported AUPRC:** MICoRe-KG 0.559±0.210, ControlAE 0.380±0.096, VAE 0.405±0.106, iVAE 0.191±0.006, residual surprise 0.375±0.096, Oracle-Z+CIR 0.990±0.004. Approximate pairwise improvements were 0.178, 0.153, 0.368 and 0.183 respectively. Reported wins: 9/10, 9/10, 10/10, 8/10. Reported one-sided matched Wilcoxon p-values: 0.004883, 0.018555, 0.000977, 0.004883; Holm-adjusted: 0.0146, 0.0186, 0.0039, 0.0146. Without raw baseline seed pairs, these specific p-values cannot be independently recalculated here.

The supplement's ten printed MICoRe-KG rows recompute to AUPRC **0.5586±0.2098**, agreeing with the rounded reported 0.559±0.210; MCC and IRA similarly agree. Arithmetic consistency is not evidence of training/data integrity.

## 5. Supplement diagnostic evidence and non-claims

- **Seed stability:** AUPRC ranges 0.233 (seed 79) to 0.926 (seed 23); mean 0.559 with high SD 0.210. Approximate t-interval for the mean [0.408,0.709].
- **Anchor matching:** mean accuracy 0.925; 9/10 seeds recover 4 assignments, seed 67 recovers 1/4; exploratory minimum-margin/AUPRC correlation r≈0.65, p≈0.040, n=10.
- **Calibration:** MICoRe ECE 0.259±0.112, Oracle 0.023±0.012; current model probabilities are poorly calibrated in absolute terms.
- **Compliance:** mean AUPRC ≈0.518 at nominal 0.2 up to ≈0.596 at nominal 1.0.
- **Effect strength:** reported mean AUPRC range ≈0.545–0.598.
- **Additional multi-target stress:** AUPRC 0.623±0.187; non-anchor AUPRC 0.683±0.148.
- **Support size:** k=8,16,32,64,128 gives AUPRC 0.575,0.584,0.596,0.592,0.587. Post-hoc support-size study only, not verified inductive few-shot generalization.
- **Sample size:** n/env=200,500,1000,1600 gives AUPRC 0.911,0.912,0.710,0.559; indicates optimization/evaluation sensitivity, *not* a natural learning curve.
- **Graph corruption:** d=4 graph has only 6 eligible lower-triangular edges. Zero, one, two flips yield mean AUPRC 0.559,0.628,0.688. Requested 0%/5% are effectively equal and 10%/20% equal. This does **not** demonstrate robustness.
- **Heavy-tailed residuals:** Gaussian CIR AUPRC 0.666 vs adaptive R-CIR 0.681, paired two-sided p≈0.131. Brier worsens 0.205→0.283, p≈0.020. Keep Gaussian default.
- **Counterfactual diagnostic:** latent RMSE 0.458±0.103→0.194±0.022, mean reduction 55.7%±10.6%; observation-space RMSE 0.0533±0.0064→0.0340±0.0036, 35.7%±8.6% reduction. **Oracle affine latent alignment occurs before residual inference**, so this is an evaluation-assisted exploratory result.

## 6. Sources of potential overstatement

1. **Latent leakage:** synthetic ground-truth Z was used for evaluation-only affine/permutation alignment **before** post-hoc CIR residual inference. This permits a representation diagnostic, not leak-free deployment inference.
2. **Transduction:** non-anchor regime observations participate in unsupervised representation updates. Calling these unseen environments is wrong.
3. **Graph:** known DAG removes graph-estimation uncertainty by assumption; the GitHub README still describes early learned NOTEARS graph discovery and should be updated for the paper version.
4. **Statistics:** primary ten-seed per-method baseline pairs and held-out raw predictions are missing from accessible outputs.
5. **Biological validity:** no completed Sachs real-data results in recovered notebooks; Sachs in manuscript is only a planned protocol.
6. **Calibration:** ECE remains high; held-out calibration, Brier and subgroup reliability testing needed.
7. **Scale/variance:** severe seed and sample-count sensitivity; require precommitted validation criteria.
8. **Figures and citations:** package contains a revised 23-page main PDF, seven article figure environments and six diagnostic vector PDFs plus a graphical abstract; separate user manuscript is 21 pages. The revised Overleaf bibliography has 22 referenced entries versus the older separate manuscript's 15. Automated citation-file matching does not prove every work supports every claim.

## 7. Formal validation protocol required before a strong journal claim

1. Generate independent train, validation and test examples from each fixed SCM seed, with train/val/test sample identifiers recorded.
2. Train representation only on control and anchor training regimes. Never optimize encoder on non-anchor test observations.
3. Match anchors and infer residuals in the **learned** coordinate system. Do not use synthetic true Z in inference or model selection; permit it only after predictions for evaluation matching.
4. Freeze architecture, hyperparameters and checkpoints before opening final test results. Export all 10 seeds for all baseline methods with paired raw predictions.
5. For unseen non-anchor adaptation, use small unlabeled support sets and disjoint evaluation queries; k=8,16,32,64,128.
6. Redo graph knowledge noise at d>=8–10 with independent corruption replicates and separate insertion, deletion and mixed noise.
7. Repeat heavy-tail and calibration studies with proper held-out calibration; report Brier/ECE and AUPRC jointly.
8. Run Sachs direct-residual and fixed-renderer semi-synthetic tests, with justified intervention labels and ambiguous perturbations excluded/labeled separately.
9. Recreate each figure and table *from published frozen logs* and archive source code, config, commit, seed, hashes and outputs.

## 8. Notebook inventory and recovered data

See `NOTEBOOK_EXECUTION_INVENTORY.md`, `recovered_notebook_inventory.csv`, and all original `.ipynb` files in `01_Recovered_Notebooks/`. All previously saved display tables were extracted as CSVs in `02_Preserved_Saved_Outputs/tables/`, every saved PNG figure in `figures/`, and notebook text output in `transcripts/`. Those are **preserved notebook display artifacts** and must not be mistaken for full raw predictions or training logs. The `05_Reported_Manuscript_Tables/` CSVs separately transcribe article/supplement metrics. Read the original cells for full experiment logic and exact parameters.

## 9. Remaining journal and packaging tasks

The older user-provided 21-page manuscript contains placeholder authors; the Overleaf revised package supplies updated references, 23-page `main.pdf`, editable TeX, 3-page supplement, figure PDFs, graphical abstract, highlights, cover letter, novelty and risk notes. Before submission: author/order/affiliations, CRediT, funding, declaration checks, public reproducibility repository, frozen test outputs, Sachs data, DOI/citation cross-check and reviewer-ready figure regeneration. No acceptance/readiness claim should be made simply because the Overleaf ZIP compiles.

## 10. Limits of this archive

Searches of accessible ChatGPT file Library and relevant past conversation context recovered several stages that were missing from the October 2026 provenance audit. This package is an **exhaustive catalog of the materials actually recovered during this session**, not a representation that every past ChatGPT chat attachment or separate local Google Colab folder is technically accessible. We did not discover a complete ten-seed CSV/checkpoint archive. Historic notebook figures/tables are accurately preserved, but the associated raw training data often exist only as notebook-generated output paths in old runtimes and cannot be recovered from those printed paths alone.
