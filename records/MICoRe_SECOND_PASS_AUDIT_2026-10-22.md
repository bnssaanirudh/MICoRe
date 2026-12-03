# MICoRe — second-pass full archive and new-research audit

**Checked:** 2026-10-22.  **Scope:** prior ChatGPT context, accessible ChatGPT Library files, earlier source ZIPs, October 12 FUSE results and public `bnssaanirudh/MICoRe` GitHub repository. 

## Bottom line

- **Recovered:** original MICoRe, H, CH, CIR, RS, definitive-v2, ARM, KBS, KG and **new MICoRe-FUSE** direction. The prior 40-MB master archive includes 18 historic source ZIPs, their extracted contents, and source audits.
- **Latest new work:** dated **2026-10-12**, MICoRe-FUSE Q1 design package plus **nine standalone prototype notebooks**, each with saved executed version, zero saved error outputs, result CSVs, diagrams and manifests. This is not a finished journal experiment.
- **Newest dated discovery:** searched 2,129 accessible Library records created 2026-10-13 through 2026-10-22. The MICoRe-name matches were October 22 copies of previously recovered archives; no distinct FUSE research result from Oct 13–21 surfaced in those records. Google Drive is not completely covered by Library's recursive listing, and local/older Colab outputs are not assumed recoverable.
- **Not a completed paper:** only *binary any-intervention* detection has preliminary FUSE results. No confirmatory mechanism-specific localizer, strong modern baselines, completed 10-seed freeze or real paired physical benchmark is recovered.
- GitHub `https://github.com/bnssaanirudh/MICoRe` currently retains earlier learned-graph NOTEARS-style README; connector yielded a latest commit from **2026-06-09** (`0a0b710f...`) rather than the KG/FUSE notebook pipeline.

## The two main paper lines must remain separate

1. Historical **MICoRe-KG**: *Knowledge-Guided Causal Residual Alignment for Intervention-Localizable Representations under Heterogeneous Perturbations*; Elsevier **Knowledge-Based Systems** draft. Manuscript-reported ten-seed AUPRC **0.559 ± 0.210**, MCC **0.811 ± 0.074**, IRA **0.602 ± 0.213**; these metrics are **printed manuscript/supplementary evidence**. The recovered executed `MICoRe_KBS_PUBLICATION_MASTER_executed.ipynb` used **`PUBLICATION_RUN=False`**, seed 11 and 96 observations/environment. Original full ten-seed model artifacts and all paired baselines were not found. Important issues: ground-truth latent alignment before inference, evaluation-regime transduction, ECE, seed variance, missing Sachs data. 
2. New **MICoRe-FUSE**: *Uncertainty-Aware Multisource Causal Residual Fusion for Intervention Localization under Heterogeneous Perturbations*. Research design proposes uncertain supplied causal graphs, paired multiple data sources, dependence-aware multiview residual mixtures, missingness, inductive queries and conditional conformal null calibration. Current nine notebooks implement **CCA/ridge-based transparent prototypes** and small-scale synthetic tests, not the full paper architecture.

## New FUSE nine-notebook execution inventory

| Notebook | Implementation/evidence | Status |
|---|---|---|
| `01_Leakage_and_Protocol_Audit.ipynb` | saved `01_Leakage_and_Protocol_Audit_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `02_Paired_SCM_and_Missingness.ipynb` | saved `02_Paired_SCM_and_Missingness_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `03_Anchor_Only_Multiview_Encoder.ipynb` | saved `03_Anchor_Only_Multiview_Encoder_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `04_MVCIR_EM_Missingness.ipynb` | saved `04_MVCIR_EM_Missingness_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `05_Uncertain_Graph_Priors.ipynb` | saved `05_Uncertain_Graph_Priors_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `06_Inductive_Frozen_Benchmark.ipynb` | saved `06_Inductive_Frozen_Benchmark_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `07_Missingness_and_Nuisance_Shift.ipynb` | saved `07_Missingness_and_Nuisance_Shift_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `08_Conformal_Null_Shift_Stress.ipynb` | saved `08_Conformal_Null_Shift_Stress_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |
| `09_Wrong_Graph_Ensemble.ipynb` | saved `09_Wrong_Graph_Ensemble_EXECUTED.ipynb`, 2 executed code cells; saved error outputs 0 | PASS in local CPU Python notebook kernel |

These tests were run in a local CPU notebook kernel and do not prove results generalize to different runs or any Google Colab setup. All nine have only two executed code cells apiece: functional but compact prototype scripts. The nine notebooks are separate from the historical 19-stage roadmap: the roadmap was not fully implemented by producing nine prototypes.

## Direct recomputation of FUSE CSV metrics

Main notebook 06 contains **36 rows** (3 seeds × 3 novel regimes × 4 methods); mean intervention prevalence **0.764983**. The label is `true_support.any(axis=1)` (whether any intervention happened), **not** per-mechanism localization AUPRC. It must not be compared with MICoRe-KG primary localization AUPRC.

| Method | Mean binary AUPRC | Mean AUROC |
|---|---:|---:|
| joint | 0.929044 | 0.833711 |
| independent | 0.928340 | 0.836362 |
| view0 | 0.916672 | 0.806204 |
| view1 | 0.914394 | 0.796878 |

Mean paired joint–independent AUPRC advantage over the nine seed/regime pairs: **0.000704**. This is near zero; no compelling fusion superiority has been established.

Notebook 07: **36 stress rows**, 3 requested source-missingness rates × 3 shared-nuisance values × 4 methods, **one seed** (not replicated). Notebook 08: 25 trials per null condition, mean false-alarm **0.098000** when exchangeable vs **0.303778** under instrument shift. Notebook 09: one-seed wrong-prior graph test, mean blind AUPRC wrong-only **0.944513**, validation-weighted **0.943990**; ensembling did not help.

## All nineteen original roadmap gates and their present evidence

| Stage | Task | Audit status | Reason |
|---:|---|---|---|
| 00 | Evidence reconciliation | Partial | October 12 historical provenance audit and claim-evidence register exist; 10-seed publication raw logs missing |
| 01 | Leakage guards | Prototype completed | Notebook 01 deliberate leakage test passes; not proof that final model APIs are leakage-free |
| 02 | Paired SCM and source missingness | Prototype completed | Notebook 02 generated independent sample IDs, two synthetic paired views, MCAR masks |
| 03 | Real physical-data manifest | Missing | No validated Causal Chambers optical/image–sensor pairing and native target annotations |
| 04 | Anchor representation model | Baseline only | Notebook 03 CCA and shift matching; proposed full nonlinear causal encoder not implemented |
| 05 | Uncertain graph priors | Prototype completed | Notebook 05 13 candidates d=8 with heuristic validation weights; not calibrated probabilities |
| 06 | Dependence-aware MV-CIR | Prototype completed | Notebook 04 joint residual EM vs independence/single view; preliminary binary detection |
| 07 | Control-null conformal testing | Prototype completed | Notebook 08 exchangeability FAR near 0.10, shifted controls FAR near 0.30 |
| 08 | Frozen primary baseline suite | Incomplete | Notebook 06 four basic prototype approaches, no strong matched CRL baseline suite |
| 09 | Primary 10-seed confirmatory experiment | Missing | Notebook 06 only 3 seeds by 3 novel regimes and no raw full-model checkpoints |
| 10 | Genuine inductive support/query protocol | Partial | Notebook 06 uses split support/query but not final neural encoder or full localization target |
| 11 | Replicated graph-uncertainty stress | Partial | Notebooks 05 and 09 single-world graph diagnostics; no full replicated edge-error sweep |
| 12 | Sensor dependence and missingness | Partial | Notebook 07 synthetic 3x3 stress grid at one seed, without confidence intervals |
| 13 | Sensitivity to compliance/effect/scale | Missing | No complete publication-grade independent-replica sensitivity matrix |
| 14 | Deintervention counterfactual study | Missing | Historical KG assisted diagnostic does not satisfy FUSE learned-space leakage-free study |
| 15 | Causal Chambers physical validation | Missing | No paired real-image/physical-sensor benchmark execution |
| 16 | Sachs biological data test | Missing | Only historical protocol; no recovered completed Sachs outputs |
| 17 | Precommitted statistics and source archive | Missing | No complete ten-seed method-matched raw predictions, p-values/CIs tied to run manifests |
| 18 | Frozen final paper with sourced figures | Missing | Prospective paper draft only; research evidence not sufficient for final submission |

## What will genuinely finish the FUSE paper

**P0 core:** build true multiview graph-compatible mechanism-localizing encoder; make final-test truth inaccessible to all training/fitting/calibration; use anchor-only representation training; create paired sample-level mechanism-target labels; add strong recent CRL/CCA/multimodal and standard fusion controls; freeze run configurations; execute 10–20 complete independent seeds with matched methods, held-out support/query regimes, per-sample predicted mechanism scores, preserved checkpoints and confidence intervals. If it still only detects *any* intervention, change title/claims rather than describing it as mechanism localization.

**P1 external robustness:** validate on at least one genuinely paired physical source with native target provenance, evaluate d≥8 graph perturbation replicates, dependence and MNAR missingness, compliance/strength/multi-target/scale sweeps, and control distribution shift or abstention behavior. Sachs is optional secondary validation with correct labeling, not a substitute for paired sources.

**Final audit:** tie every table and figure to frozen logs, state unresolved/negative results, check real data provenance, methods and citation mapping, complete author's details/declarations, and only then select final journal package.

## Preserved raw source archives

- `MICoRe_ALL_HISTORY_NOTEBOOKS_RESULTS_2026-10-22.zip`: parent archive containing 18 prior source ZIPs and extracted materials.
- `MICoRe_FUSE_Phase2_9_Standalone_Notebooks_TESTED.zip`: all nine source and executed notebooks, CSVs, manifests, plots, SHA256SUMS, execution reports.
- `MICoRe_FUSE_Q1_Research_Upgrade_Package.zip`: prospective research design, 19-stage roadmap, manuscript draft, claim register and separate toy smoke test.
- `MICoRe_KG_Full_History_and_Recovered_Notebooks.zip`: older notebooks, saved HTML tables transcribed to CSV and provenance, manuscripts and supplementary results.

The file `00_Setup_Reproducibility_Standalone.zip` that appeared on Oct 12 **does not belong to MICoRe** (its filenames identify a TrustSepsisX/GRU/TCN series) and has correctly not been merged. Do not treat source ZIP duplicates as additional unique experiments.
