# Text extraction: MICoRe_FUSE_Complete_Supplementary_Research_Record.pdf

Source ID: libfile_1745e9abca408191872c757a4e56918c. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 10>
 MICoRe-FUSE: Supplementary Research Record, Reproducibility
          Audit and Historical Numerical Evidence
                                    Anonymous Authors
                                 Withheld for anonymous review




Abstract
This supplemental research dossier inventories the recovered MICoRe research sequence,
distinguishes saved notebook executions from manuscript-reported aggregates, reproduces
numerical summaries from archived CSVs, and identifies validation work not yet performed.
It is a provenance companion to a research-stage Elsevier manuscript, not an independent
claim of a publication-grade confirmatory experiment. Manuscript status: 6 November 2026.


1. Evidence definitions and exclusion rules
    Executed quick result (Q). A saved notebook output generated under a limited,
usually one-seed or three-seed configuration. Successful cell execution does not establish
publication-scale replication.
    Manuscript-transcribed result (M). A value printed in an older paper or supplement
and copied into a traceable table. Arithmetic may be rechecked but original trained models
and raw per-method seed predictions may not be recoverable.
    Prototype result (P). Saved results from one of nine independently executed October
2026 MICoRe-FUSE synthetic notebooks, with archived CSV output. These are preliminary
and principally concern binary intervention presence.
    SMOKE-only framework (S). An executable V3 notebook locally tested for function-
ality but without verified full PAPER-mode efficacy results.
    Missing (X). No valid output was found in the recovered records; a named notebook,
intended experiment, or promised result does not count as execution.
    AUPRC measurements from different tasks, label definitions, training splits, and prevalence
distributions cannot be pooled or ranked against one another. The older KG publication
support-AUPRC is a per-mechanism localization endpoint, while the completed early FUSE
study evaluates whether any mechanism was intervened upon at the sample level. No
historical aggregate is inserted into V3 primary results.

2. Research development history: all distinct stages
2.1. Original learned graph, H, CH/CIR and definitive v2
    The early MICoRe learned-graph quick run (seed 11, 1800 samples, 18 epochs) gave MCC
0.3922, intervention F1 0.667, and graph F1 0. Alternative VAE and iVAE MCC values
were 0.4214 and 0.4862; noMI, noDAG and noEnvEncoder MICoRe MCC values were 0.4392,
0.3902, and 0.4032. The learned graph did not recover the expected structure.
<PARSED TEXT FOR PAGE: 2 / 10>
    MICoRe-H (one seed, 1600 samples, 20 epochs) attained MCC 0.5632, support AUROC
0.6527, support AUPRC 0.2173, and intervention strength correlation −0.0634; associated
readiness gates failed. The original MICoRe-CH execution was recovered separately from
the full historical master archive (seed 11, 1800 samples, full_run=false). Its saved
quick_results.csv gives MCC 0.409867, support AUPRC 0.256153, support AUROC
0.754724, graph F1 0.666667, and strength correlation 0.427715. However, nearly uniform
learned edge gates and non-improved deintervention MMD leave causal recovery unresolved.
This archived executed CH notebook is additional to the twenty notebooks in the smaller
KG-only inventory.
    Oracle-first MICoRe-CIR achieved intervention-support AUPRC 0.9962 and AUROC
0.9990 with oracle causal variables/graph; strength correlation was 0.9854 and strength
RMSE 0.1735. This is a diagnostic of the residual inference subproblem given true coordinates,
not a result from learnable raw data. Definitive v2 similarly gave oracle-Z+oracle-A AUPRC
0.99246 while its best integrated one-seed result was 0.53155 and variant performance differed
substantially.
    MICoRe-RS attained MCC 0.3080, direct AUPRC 0.2124, integrated AUPRC 0.1867,
IRA 0.1636 and graph F1 0 (SHD 8), failing all nine recorded readiness gates. These negative
results are retained rather than collapsed into a favorable final score.

2.2. ARM, KBS anchor formulation and KG publication master
    MICoRe-ARM’s verified single seed gave MCC 0.9006, support AUPRC 0.9185, AUROC
0.9689, and IRA 0.9421, against ControlAE AUPRC 0.3326. The separate five-seed validation
(seeds 11, 23, 37, 41, 53) gave representation MCC 0.7038 ± 0.0611, support AUROC
0.9440 ± 0.0400, AUPRC 0.7019 ± 0.2036, strength correlation 0.8524 ± 0.1905, and IRA
0.7741±0.1548. Integrated learned-graph AUPRC was 0.6840±0.2731 and graph F1 remained
0.0 ± 0.0.
    The small KBS anchor test (three seeds, 320 observations per environment) reported
all-regime support AUPRC 0.94456 ± 0.03032, anchor AUPRC 0.96005 ± 0.02838, transfer
AUPRC 0.93496 ± 0.02218, MCC 0.90041 ± 0.02621, and IRA 0.96713 ± 0.01420. These
results are not a leak-free prospective transfer experiment and do not reproduce the later
ten-seed paper.
    The recovered KG publication-master notebook was executed in SMOKE mode:
PUBLICATION_RUN=False, one seed (11), 96 samples per environment, 8 control epochs, 4
round epochs and 2 rounds. It printed AUPRC 0.925611, MCC 0.847054, IRA 0.931159,
and ECE 0.157223; Sachs files were absent. This single-seed quick result must not be used
as execution evidence for the historical ten-seed manuscript protocol (1600 samples per
environment).

3. Historical MICoRe-KG ten-seed manuscript record
3.1. All reported baseline aggregates
3.2. All ten reported MICoRe-KG seed values
3.3. Reported inferential tests, graph, sample-size and support-size diagnostics
    The manuscript reported paired Wilcoxon and Holm-corrected comparisons against VAE,
iVAE, ControlAE and residual surprise. These tests could not be independently reproduced

                                              2
<PARSED TEXT FOR PAGE: 3 / 10>
Table 1: MICoRe-KG publication manuscript Table 1; transcribed, not independently regenerated. AUPRC
denotes mechanism-level support localization. “NR” = not reported.
 Method                      MCC          AUPRC        Non-anchor AUPRC               IRA       Strength corr.           ECE
 MICoRe-KG            0.811 ± 0.074   0.559 ± 0.210           0.547 ± 0.192   0.602 ± 0.213     0.717 ± 0.161    0.259 ± 0.112
 ControlAE            0.714 ± 0.092   0.380 ± 0.096           0.421 ± 0.137   0.363 ± 0.125     0.752 ± 0.132    0.389 ± 0.044
 VAE                  0.558 ± 0.070   0.405 ± 0.106           0.449 ± 0.128   0.451 ± 0.126     0.703 ± 0.160    0.298 ± 0.035
 iVAE                 0.460 ± 0.055   0.191 ± 0.006           0.199 ± 0.012   0.249 ± 0.061     0.644 ± 0.183    0.719 ± 0.004
 Residual surprise    0.714 ± 0.092   0.375 ± 0.096           0.415 ± 0.133   0.410 ± 0.123               NR     0.441 ± 0.009
 Oracle-Z+CIR         1.000 ± 0.000   0.990 ± 0.004           0.986 ± 0.006   0.994 ± 0.002     0.971 ± 0.035    0.023 ± 0.012



Table 2: Printed KG supplementary per-seed values. These rows reproduce mean support AUPRC 0.5586
with sample SD 0.2098 but do not prove the training runs.
                 Seed      MCC        Support AUPRC           Non-anchor AUPRC                IRA      ECE
                      11   0.906                      0.581                      0.556        0.589    0.225
                      23   0.914                      0.926                      0.877        0.926    0.106
                      37   0.751                      0.741                      0.582        0.817    0.198
                      41   0.712                      0.313                      0.330        0.352    0.312
                      53   0.793                      0.483                      0.504        0.583    0.238
                      67   0.751                      0.512                      0.635        0.539    0.321
                      79   0.781                      0.233                      0.227        0.207    0.434
                      83   0.787                      0.447                      0.410        0.607    0.407
                      97   0.915                      0.592                      0.593        0.609    0.098
                     101   0.802                      0.758                      0.751        0.792    0.253


because the original paired baseline seed rows and raw predictions were not found. The
printed adjusted p-values must remain labeled historical reports. For graph corruption, the
four-node ordering creates six eligible directed parent edges; requested corruption percentages
map to coarse integer edit counts. For increasing training volume, the observed decreasing
support AUPRC is an unresolved limitation.

4. Completed FUSE prototype: complete experimental roll-up
   All nine Phase-2 FUSE notebooks ran in a local CPU Python environment and saved
outputs without notebook errors. The simulator used paired synthetic mechanism-indexed
observation views. The original completion is a working prototype and not the full proposed
nonlinear latent or physical multisensor system.

4.1. Primary sample-level binary intervention detection: per seed and regime




                                                              3
<PARSED TEXT FOR PAGE: 4 / 10>
 Table 3: Historical KG published diagnostic aggregates; no new execution performed for the supplement.
   Diagnostic                                                                Manuscript-reported values
   Graph disagreement count                                                  0 edits: 0.559; 1 edit: 0.628; 2 edits: 0.688
                                                                             support AUPRC
   Sample size per environment                                               200: 0.911; 500: 0.912; 1000: 0.710; 1600:
                                                                             0.559
   Unlabeled support size                                                    k =8: 0.575; 16: 0.584; 32: 0.596; 64: 0.592;
                                                                             128: 0.587
   Compliance / response rate                                                AUPRC near 0.518 at nominal 0.2; near 0.596
                                                                             at 1.0
   Multiple mechanism targets                                                AUPRC 0.623 ± 0.187; non-anchor 0.683 ±
                                                                             0.148
   Heavy-tail alternate                                                      Gaussian AUPRC 0.666 vs Student-t 0.681;
                                                                             paired p ≈ 0.131
   Probability reliability                                                   Brier 0.205 (Gaussian) vs 0.283 (adaptive),
                                                                             p ≈ 0.020
   Anchor matching                                                           Mean 0.925; 9/10 full assignment, one seed
                                                                             1/4
   Oracle-aligned counterfactual                                             Latent RMSE 0.458 → 0.194; observation
                                                                             RMSE 0.0533 → 0.0340




                                                      Sample count sensitivity (historical manuscript)
                                    1.0
           Reported support AUPRC




                                    0.8


                                    0.6


                                    0.4


                                    0.2

                                                                                    Reported aggregate only; not regenerated
                                    0.0
                                          200   400         600       800        1000       1200         1400        1600
                                                                  samples per environment



Figure 1: Historical reported sample-size AUPRC, which is nonmonotonic; not a new benchmark replication.




                                                                         4
<PARSED TEXT FOR PAGE: 5 / 10>
                                                      Graph disagreement diagnostic (historical manuscript)
                                    1.0
           Reported support AUPRC




                                    0.8


                                    0.6


                                    0.4


                                    0.2

                                                                                        Reported aggregate only; not regenerated
                                    0.0
                                          0.00   0.25       0.50       0.75      1.00      1.25    1.50        1.75         2.00
                                                              actual supplied graph edge disagreements



Figure 2: Historical graph-edit diagnostic in actual whole-edge disagreement counts, not nominal corruption
percentages.




                                                         Support-size diagnostic (historical manuscript)
                                    1.0
           Reported support AUPRC




                                    0.8


                                    0.6


                                    0.4


                                    0.2

                                                                                        Reported aggregate only; not regenerated
                                    0.0
                                                 20           40          60           80            100              120
                                                                         support samples



    Figure 3: Historical KG reported support-size sensitivity; not an inductive untouched-regime test.




                                                                             5
<PARSED TEXT FOR PAGE: 6 / 10>
                    Table 4: Archived binary AUPRC by seed, novel
                    regime and method. Each value is directly read from
                    06_inductive_benchmark/per_seed_per_regime_metrics.csv.
                    The joint–independent difference is descriptive; do not
                    treat nine nested evaluations as nine independent world
                    draws.

            Seed    Regime      Prev.           Joint   Indep.    View 0     View 1         Joint-Ind.
              11            0    0.709     0.9256       0.9044     0.8985    0.9075          +0.0211
              11            1    0.915     0.9747       0.9803     0.9681    0.9654           -0.0056
              11            2    0.715     0.8557       0.8576     0.8510    0.8478           -0.0019
              23            0    0.661     0.8617       0.8735     0.8449    0.8382           -0.0119
              23            1    0.891     0.9757       0.9723     0.9702    0.9655          +0.0034
              23            2    0.685     0.9266       0.9221     0.9206    0.8909          +0.0045
              37            0    0.715     0.9174       0.9271     0.9091    0.9151           -0.0097
              37            1    0.909     0.9897       0.9898     0.9909    0.9836           -0.0002
              37            2    0.685     0.9344       0.9278     0.8967    0.9155          +0.0066

   The mean prevalence in the 36-row summary table was 0.764983 (repeated four times for
each seed–regime unit). Joint mean binary AUPRC is 0.929044; independent is 0.928340;
view 0 is 0.916672; view 1 is 0.914394. The joint–independent difference is +0.0007037. Only
four of nine paired evaluations are positive. Mean binary AUROC is 0.833711 joint versus
0.836362 independent, so the comparison is not uniformly favorable.

4.2. Missingness and correlated shared nuisance: one-seed stress grid


Table 5: One-seed FUSE stress AUPRC; joint minus independent differences. The archived design covered
three requested missing rates × three nuisance levels, all from seed 41.
      Requested dropout   Shared nuisance SD      Joint AUPRC    Indep. AUPRC      Delta     One-view fraction
                   0.00                  0.00           0.9048          0.8976   +0.0072                 0.000
                   0.00                  0.45           0.8963          0.8861   +0.0102                 0.000
                   0.00                  1.00           0.9139          0.9113   +0.0026                 0.000
                   0.25                  0.00           0.9035          0.9033   +0.0002                 0.375
                   0.25                  0.45           0.9128          0.8971   +0.0156                 0.475
                   0.25                  1.00           0.9220          0.9346    -0.0126                0.460
                   0.55                  0.00           0.9051          0.8937   +0.0114                 0.790
                   0.55                  0.45           0.8975          0.9128    -0.0152                0.815
                   0.55                  1.00           0.8813          0.8609   +0.0204                 0.800



   The experiment enforced that at least one source survived per sample. The apparent
achieved missing-rate distribution therefore differs from a naive independent dropout law.
The stress table is not a replicated MCAR/MAR/MNAR comparison.

4.3. Exchangeable and shifted controls: all twenty-five paired trials




                                                         6
<PARSED TEXT FOR PAGE: 7 / 10>
                 Table 6: Every archived conformal null-test trial. Each
                 uses 180 calibration and 180 test-control samples, nominal
                 α = 0.10.

                Trial   Exchangeable alarm rate    Shifted-control alarm rate
                   0                      0.0722                       0.2833
                   1                      0.0444                       0.3056
                   2                      0.0722                       0.2556
                   3                      0.0667                       0.2944
                   4                      0.0722                       0.2444
                   5                      0.1222                       0.2833
                   6                      0.1167                       0.3556
                   7                      0.1056                       0.3111
                   8                      0.0722                       0.2778
                   9                      0.1278                       0.3389
                  10                      0.0444                       0.3500
                  11                      0.1056                       0.2889
                  12                      0.1000                       0.2889
                  13                      0.0778                       0.2111
                  14                      0.0944                       0.3778
                  15                      0.1167                       0.3167
                  16                      0.1333                       0.4000
                  17                      0.1611                       0.3000
                  18                      0.0667                       0.2833
                  19                      0.1167                       0.3222
                  20                      0.1000                       0.3333
                  21                      0.0889                       0.2500
                  22                      0.1500                       0.3111
                  23                      0.1111                       0.2944
                  24                      0.1111                       0.3167

Mean false alarm was 0.098 on exchangeable controls and 0.30378 on shifted controls. Under
test-control shift, no finite-sample validity claim is made.

4.4. Graph candidates and held-out wrong-graph controls
    Thirteen candidates were generated in the isolated graph-prior prototype at d = 8 using
edit counts and heuristic validation weights. In a separate one-seed wrong-graph study,
weighted ensemble mean binary AUPRC was 0.943990 compared with 0.944513 for the
wrong-prior-only comparator. This is a small negative result; graph weights are not calibrated
posteriors over the true DAG. The original per-candidate and per-regime CSVs are preserved
in the source archive. No graph stress statistic is promoted to publication-scale evidence.




                                              7
<PARSED TEXT FOR PAGE: 8 / 10>
5. Execution inventory, archival boundaries and source maps
5.1. Twenty recovered historical notebook files
    The historic archive preserves twenty unique notebook files (ten with saved executions). It
also includes 57 extracted HTML result tables and 28 saved figures. There are no saved cell
error outputs in the ten executed versions, but saved execution and paper-scale evaluation
are different concepts.

                  Table 7: Notebook execution inventory from recovered
                  historical archive, including unexecuted sources.

Notebook                                                  Code    Executed    Outputs    Errors
00_Evidence_Arithmetic_Audit.ipynb                 5        0                        0        0
MICoRe_ARM_5seed_validation_executed.ipynb        17       17                       21        0
MICoRe_ARM_FINAL_verified.ipynb                   16        0                        0        0
MICoRe_ARM_FINAL_verified_executed.ipynb          16       16                       12        0
MICoRe_CIR_oracle_first.ipynb                     17        0                        0        0
MICoRe_CIR_oracle_first_executed.ipynb            17       17                       13        0
MICoRe_Diagnostics_and_FullRun_Gate.ipynb         23        0                        0        0
MICoRe_FINAL_definitive_v2.ipynb                  24        0                        0        0
MICoRe_FINAL_definitive_v2_executed.ipynb         24       24                       18        0
MICoRe_H_research_notebook.ipynb                  23        0                        0        0
MICoRe_H_research_notebook_executed.ipynb         23       23                       22        0
MICoRe_KBS_ADVANCED.ipynb                         22        0                        0        0
MICoRe_KBS_ADVANCED_executed.ipynb                22       22                       18        0
MICoRe_KBS_PUBLICATION_MASTER.ipynb               29        0                        0        0
MICoRe_KBS_PUBLICATION_MASTER_executed.ipynb      29       29                       25        0
MICoRe_KBS_anchor_final_executed.ipynb            12       12                       10        0
MICoRe_RS_residual_separable_representation.ipynb 21        0                        0        0
                                                  21
MICoRe_RS_residual_separable_representation_executed.ipynb 21                       16        0
MICoRe_full_experiment_suite.ipynb                19        0                        0        0
MICoRe_full_experiment_suite_executed.ipynb       19       19                       22        0

5.2. Nine FUSE prototype notebooks
5.3. V3 notebooks N10–N21 and evidence gates
    The twelve independent V3 notebook sources and common core are preserved in the V3
archive. The frozen core declares five development seeds and twenty disjoint PAPER seed
values. N11 selects the first twelve from that twenty-seed PAPER pool in its current full-run
configuration. Local SMOKE pass is not a full scientific result. A separately generated set of
notebooks defaults to PAPER mode, but no eligible full results were found in the recovered
research corpus as of 6 November 2026.




                                              8
<PARSED TEXT FOR PAGE: 9 / 10>
Table 8: Completed local CPU prototype stages (each contains saved executed notebook code and outputs).
ID         Primary investigation                                                        Evidence
01         Leakage guards, group separation and truth-label tests                       Prototype
                                                                                        PASS
02         Paired nonlinear structural simulator and MCAR masks                         Prototype
                                                                                        PASS
03         Anchor-only cross-view coordinate matching                                   Prototype
                                                                                        PASS
04         Joint Gaussian residual mixture and missing-view marginal                    Prototype
                                                                                        PASS
05         Finite expert DAG candidate ensemble, d = 8                                  Prototype
                                                                                        PASS
06         Binary any-intervention comparison, three seeds × three regimes              Prototype
                                                                                        PASS
07         Source loss and correlated nuisance grid, one seed                           Prototype
                                                                                        PASS
08         Conformal control-null Monte Carlo under shift                               Prototype
                                                                                        PASS
09         Wrong-graph ensemble negative-control test                                   Prototype
                                                                                        PASS


                      Table 9: All V3 notebook roles and evidence status.

 ID         Planned experiment                                                Recovered status
 N10        Strict leakage and split-protocol canaries                SMOKE;       PAPER
                                                                      guard available
 N11        Primary twelve-seed mechanism-localization baseline PAPER outcomes ab-
            comparison                                                sent
 N12        Strong internal baselines and negative controls           SMOKE only
 N13        Dimension, data size, runtime                             SMOKE only
 N14        Expert graph edge corruption and candidate weighting SMOKE only
 N15        Correlated source error; MCAR/MAR/MNAR masks              SMOKE only
 N16        Intervention effect, compliance, and multi-target stress SMOKE only
 N17        Calibration and shifted-null failure                      SMOKE only
 N18        Disjoint inductive support/query by k                     SMOKE only
 N19        Strict authentic paired-physical data adapter             BLOCKED: no vali-
                                                                      dated data
 N20        Isolated synthetic oracle graph and mechanism diagnos- SMOKE only
            tics
 N21        Master evidence freeze, paired tests, plotting and hashes SMOKE;       PAPER
                                                                      data absent




                                                  9
<PARSED TEXT FOR PAGE: 10 / 10>
6. Threats to validity and required publication evidence
    Statistical power: primary V3 mechanism-level experiment with at least ten untouched
independent worlds, fixed across methods, full per-sample predictions, calibration observations,
performance confidence intervals and adjusted testing.
    Baseline fairness: a full-feature logistic model must receive the same weak anchor
regime supervision and identical splits as the fusion head; negative controls must isolate the
graph, anchors and source dependence.
    Causal semantics: the current synthetic design maps channels to mechanisms by
construction; it does not prove nonlinear latent identification from arbitrary images.
    Historical transduction: prior KG representation fitting used non-anchor observations
and true-latent evaluation alignment before a residual diagnostic; transfer claims must not
be inherited.
    Real data: Causal Chambers/PRONTO provide genuine modalities but no validated
paired mechanism-response dataset is loaded here; study-specific experimental target labels
cannot be substituted without review for samplewise compliance support.
    Conformal guarantee: the empirical shifted-control false alarm of 30.4% contradicts
blanket OOD calibration.
    Code provenance: original project repository history may describe an older NOTEARS-
style learned-graph model, not the current FUSE V3 notebook implementation. Version-lock
before release.

7. Source archives, reproducibility and integrity
   The companion evidence ZIP contains the recovered historical KG notebooks/tables/figures,
the nine completed FUSE prototype notebooks and raw CSVs, the original anonymous
Elsevier working draft, the original KG Overleaf package, and the V3 source notebooks.
The new manuscript source and this supplement have additional regenerated figures and an
independent arithmetic recheck JSON. Source archives remain separate instead of merging
incompatible experiments into fabricated single protocols. Before publication, regenerate
the main confirmatory tables from frozen individual predictions, store checksums and
environment configurations, check source licenses, and finalize author metadata/declarations
outside the anonymous manuscript.




                                              10

