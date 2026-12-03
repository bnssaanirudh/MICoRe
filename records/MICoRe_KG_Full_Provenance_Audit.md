# MICoRe-KG — Results, notebook, and manuscript provenance audit

**Audit date:** 12 October 2026  
**Target journal:** *Knowledge-Based Systems* (Elsevier)  
**Current manuscript:** *Knowledge-Guided Causal Residual Alignment for Intervention-Localizable Representations under Heterogeneous Perturbations*  
**Source:** user-uploaded `MICoRe_KG_KBS_Overleaf_Package.zip`, recovered publication master notebooks from the user's Library, plus `bnssaanirudh/MICoRe` GitHub README.  
**Status:** historical manuscript results transcribed and partially arithmetically checked, not independently regenerated from ten-seed experiment logs.

## 1. Files actually recovered

- `main.tex` and `main.pdf` (**23 pages**); supplement `supplementary.tex` and `supplementary.pdf` (**3 pages**).
- Seven main-article figure environments (architecture and six separate vector-PDF diagnostic plots); graphical abstract; 22 matched inline bibliography entries and citations.
- The uploaded Overleaf ZIP contains **no `.ipynb`, raw predictions, training checkpoints, seed-level baseline table, or ten-seed experiment logs**. The supplement supplies a **ten-seed MICoRe-KG-only** numeric table.
- From Library: `MICoRe_KBS_PUBLICATION_MASTER.ipynb` (unexecuted) and `MICoRe_KBS_PUBLICATION_MASTER_executed.ipynb` (executed **smoke** run).
- `RUN_FULL_EXPERIMENTS.md` from earlier work documents the 10-seed / 1600-samples / 100-control-epochs / 6-round, 35-epoch publication plan, but is **a plan**, not a completed run report.
- GitHub repository `https://github.com/bnssaanirudh/MICoRe` currently describes an **earlier learned-graph / NOTEARS** formulation. Its README must not be cited as proof that the supplied-graph MICoRe-KG manuscript experiments ran.

## 2. Main reported table (manuscript Table 1)

| Method | MCC | Support AUPRC | Non-anchor AUPRC | IRA | Strength correlation | ECE |
|---|---|---|---|---|---|---|
| MICoRe-KG | 0.811±0.074 | 0.559±0.210 | 0.547±0.192 | 0.602±0.213 | 0.717±0.161 | 0.259±0.112 |
| ControlAE | 0.714±0.092 | 0.380±0.096 | 0.421±0.137 | 0.363±0.125 | 0.752±0.132 | 0.389±0.044 |
| VAE | 0.558±0.070 | 0.405±0.106 | 0.449±0.128 | 0.451±0.126 | 0.703±0.160 | 0.298±0.035 |
| iVAE | 0.460±0.055 | 0.191±0.006 | 0.199±0.012 | 0.249±0.061 | 0.644±0.183 | 0.719±0.004 |
| Residual surprise | 0.714±0.092 | 0.375±0.096 | 0.415±0.133 | 0.410±0.123 | not reported | 0.441±0.009 |
| Oracle-Z + CIR | 1.000±0.000 | 0.990±0.004 | 0.986±0.006 | 0.994±0.002 | 0.971±0.035 | 0.023±0.012 |

**Provenance:** the values above are printed in `main.tex` under the matched synthetic comparison; they do not come from recovered raw logs.

## 3. Ten-seed values and independent arithmetic check

|   seed |   mcc |   support_auprc |   nonanchor_auprc |   ira |   ece |
|-------:|------:|----------------:|------------------:|------:|------:|
|     11 | 0.906 |           0.581 |             0.556 | 0.589 | 0.225 |
|     23 | 0.914 |           0.926 |             0.877 | 0.926 | 0.106 |
|     37 | 0.751 |           0.741 |             0.582 | 0.817 | 0.198 |
|     41 | 0.712 |           0.313 |             0.33  | 0.352 | 0.312 |
|     53 | 0.793 |           0.483 |             0.504 | 0.583 | 0.238 |
|     67 | 0.751 |           0.512 |             0.635 | 0.539 | 0.321 |
|     79 | 0.781 |           0.233 |             0.227 | 0.207 | 0.434 |
|     83 | 0.787 |           0.447 |             0.41  | 0.607 | 0.407 |
|     97 | 0.915 |           0.592 |             0.593 | 0.609 | 0.098 |
|    101 | 0.802 |           0.758 |             0.751 | 0.792 | 0.253 |

- Recomputed from the ten **printed/rounded** supplementary MICoRe-KG rows: **support AUPRC 0.5586±0.2098** (sample SD). This agrees with the reported **0.559±0.210** after rounding.
- Recomputed MCC **0.8112±0.0740** and IRA **0.6021±0.2135** (rounding may slightly change presentation).
- This verifies the **arithmetic of one reported ten-row table**, **not** its origin, training protocol, data integrity, or statistical validity.
- Supplement reports primary one-sided Wilcoxon p-values 0.004883 (ControlAE), 0.018555 (VAE), 0.000977 (iVAE), 0.004883 (residual surprise); Holm-adjusted 0.0146, 0.0186, 0.0039, 0.0146 respectively. **Cannot independently reproduce** these paired tests because corresponding per-seed baseline values are not present in this package.

## 4. Critical discovered provenance discrepancy

`MICoRe_KBS_PUBLICATION_MASTER_executed.ipynb` records:

```python
PUBLICATION_RUN = False
SEEDS = [11]
N_PER_ENV = 96
CONTROL_EPOCHS = 8
ROUND_EPOCHS = 4
ROUNDS = 2
```

All 29 code cells have saved execution counts; there are zero saved error outputs. The main experiment cell prints MICoRe-KG **support AUPRC 0.925611** for its single smoke seed (seed 11). The manuscript supplementary row for seed 11 reports **AUPRC 0.581** at publication scale (1600 samples/environment). **These are not the same experiment** and should not be directly compared as an inconsistency in training outcomes. They do prove that the recovered executed notebook cannot independently support the reported ten-seed article results. The executable notebook explicitly says `PUBLICATION_RUN=False` is a smoke test.

## 5. Supplementary result-source map

| Manuscript / supplementary claim | Location of printed evidence | Independent source located? | Necessary rerun/action |
|---|---|---|---|
| 10-seed AUPRC/MCC/IRA + baselines | `main.tex` Table 1; `supplementary.tex` seed table | Printed values only; no full baseline per-seed logs | Frozen 10-seed matched train/validation/test rerun with CSVs and checkpoints |
| Paired Wilcoxon + Holm | `supplementary.tex` section 3 | Only p-values, not seed-level baseline pairs | Export 10 paired observations per method |
| Gaussian vs R-CIR: AUPRC 0.666 vs 0.681 | `supplementary.tex` heavy-tail | Manuscript aggregate only | Export seed-level results plus coverage and Brier |
| R-CIR Brier 0.283 vs 0.205 | `supplementary.tex` heavy-tail | Manuscript aggregate only | Paired raw Brier values and sensitivity sweep |
| Support sizes k=8,16,32,64,128 | `supplementary.tex` support-size table | Aggregate only; transductive | Frozen encoder; distinct support and query samples from held-out environments |
| Samples/environment 200,500,1000,1600: AUPRC 0.911,0.912,0.710,0.559 | `supplementary.tex` sample-size | Aggregate only; non-monotonic | Independent replicas with identical evaluation rules and standardized training budgets |
| Graph perturbation: 0,1,2 disagreements gives AUPRC 0.559,0.628,0.688 | `supplementary.tex` graph perturbation | Aggregate only; only 4 nodes | 8-10+ nodes, replicated deletion/addition/mixed graph errors |
| Latent counterfactual RMSE 0.458→0.194 | `supplementary.tex` counterfactual | Oracle-aligned diagnostic; no raw pairs | Evaluate learned-space counterfactual without target-latent alignment |
| Observation counterfactual RMSE 0.0533→0.0340 | `supplementary.tex` counterfactual | Oracle-aligned diagnostic; no raw pairs | Export paired test samples and predictions |
| Anchor matching 0.925 | `supplementary.tex` anchor diagnostics | Aggregate and 9/10 perfect + seed 67 1/4 | Hold-out anchor identities and fix model selection |
| Sachs biological data | `supplementary.tex` final protocol; original notebook Sachs cell | Notebook explicitly reports missing input files | Curate dataset, perturbation manifest, matched controls and external validation |

## 6. Method and precise novelty boundary

- Observation $X$ is an unknown nonlinear rendering of latent $Z$ under a supplied DAG $A$.
- Learned residuals correspond to graph-defined mechanisms: estimated coordinate minus estimated causal parent function.
- A small anchor panel contains one dominant but hidden intervention per anchor, with different dominant mechanisms; a maximum-weight matching aligns residual coordinates.
- **CIR** uses an anchored mixture over control/responder residuals to infer sample-specific support and effect strength; **IRA** measures whether evidence localizes to the correct mechanism.
- Heterogeneous non-anchor regimes can repeat targets, cause multi-target shifts, have partial compliance and weak effects.
- Do **not** claim end-to-end graph discovery, fully inductive unseen-environment generalization, stable graph-robustness, or real-data validation on present evidence.

## 7. Core validity risks to repair

1. Current `affine_align_with_inverse()` uses **ground-truth latent Z before residual fitting/scoring**, so support localization results are evaluation-assisted, not entirely deployable.
2. Non-anchor observations are used in unsupervised representation training, so evaluations on those regimes are **transductive**, not held-out transfer.
3. Calibration ECE is much larger than the oracle; add reliability diagrams, Brier, calibration splits, and groupwise diagnostics.
4. Low-dimensional graph perturbation flips only 0-2 eligible edges, with apparent performance *increasing* under corruption. Do not report robustness until a replicated larger-D study.
5. AUPRC is seed-sensitive (SD 0.210) and sample-count-sensitive; log checkpoints, validation-based selection, training budgets, and failure cases.
6. Sachs data plus intervention manifest are absent from the recovered executed notebook; no observed biological benchmark outputs are available.
7. The GitHub README emphasizes **learned graph / NOTEARS** while this manuscript assumes a supplied graph. Clarify version history; avoid mixing methodologies and code provenance.

## 8. Notebook/run priority matrix

| Priority | Notebook to execute/build | Minimum acceptance check | Current state |
|---|---|---|---|
| P0 | `00_existing_master_smoke` | Run original master as smoke, log hash, seed and config | Existing executed master recovered; one-seed smoke only |
| P0 | `01_frozen_leakage_audit` | Unit tests proving training never reads test regimes or ground-truth Z | **NEW REQUIRED** |
| P0 | `02_inductive_dataset_generation` | Independent train/validation/test SCM draws, controlled hidden targets, 8–10+ node stress graph | **NEW REQUIRED** |
| P0 | `03_anchor_only_training` | Learn representation on control + anchor *training* data only; no non-anchor samples | **NEW REQUIRED** |
| P0 | `04_matched_baselines` | Same graph, splits, budget across MICoRe-KG, AE, VAE, iVAE and chance controls | **NEW REQUIRED** |
| P0 | `05_frozen_latent_space_cir` | Residual fitting and anchor correspondence in learned space only | **NEW REQUIRED** |
| P0 | `06_confirmatory_10seed` | Per-seed checkpoint, predictions, sample IDs and metadata; no test-driven tuning | **NEW REQUIRED** |
| P0 | `07_statistics_coverage` | Recompute paired tests with exact per-seed results, Holm, CIs, effect sizes | New verification notebook provided; real data missing |
| P1 | `08_support_size` | Disjoint adaptation support/test from unseen regimes, k=8–128 | **NEW REQUIRED** |
| P1 | `09_shift_and_compliance` | Five compliance and five strength levels, repeated & multiple targets | **NEW REQUIRED** |
| P1 | `10_heavy_tail_calibration` | Gaussian vs R-CIR, held-out calibration; Brier, ECE, AUPRC | **NEW REQUIRED** |
| P1 | `11_graph_corruption` | 8–10+ latent variables; add/delete/reverse, independent repeats | **NEW REQUIRED** |
| P1 | `12_anchor_diversity` | k anchor count, duplicates, low diversity, identification failures | **NEW REQUIRED** |
| P1 | `13_counterfactual` | Learned-space inference first, oracle only an upper-bound arm | **NEW REQUIRED** |
| P1 | `14_sachs_direct` | Public Sachs dataset + provenance-checked target/control manifest | Existing stub; files missing; **NEW REQUIRED** |
| P1 | `15_sachs_semisynthetic` | Fixed renderer and disjoint biological train/test environments | **NEW REQUIRED** |
| P1 | `16_real_CRL_baselines` | Official implementation of assumptions-matched recent comparator | **NEW REQUIRED** |
| P0 | `17_final_provenance_export` | Complete raw CSVs, config, commits, SHA-256, paper figures, table script | New audit notebook provided; publication artifacts pending |

**Order:** 01 → 02 → 03 → 04 → 05 → 06 → 07; then sensitivity notebooks 08–13; Sachs 14–15; baselines 16; freeze 17. Do **not** run the original single master at `PUBLICATION_RUN=True` and treat it as definitive without first correcting its inductive protocol and oracle alignment.

## 9. Reproducibility artefacts still required

Per-method per-seed evaluation CSV with dataset ID, graph hash, split IDs, condition, seed, method, AUPRC, AUROC, IRA, MCC, ECE, Brier; per-sample predictions with true support used **only for scoring**; model checkpoints and fixed configs; experiment journal and resource telemetry; main and ablation plots regenerated from raw results; synthetic generator code; Sachs source provenance, exact target manifest, and participant/sample split.

## 10. Current verdict

**The existing document is a 23-page working paper with nontrivial synthetic evidence described in its manuscript. The recovered executable evidence confirms an end-to-end smoke test only. The reported ten-seed publication results have not been independently tied to raw logs.** KBS submission should wait for the P0 leakage-free rerun and provenance freeze; Sachs and external baseline validation materially strengthen the scientific case.
