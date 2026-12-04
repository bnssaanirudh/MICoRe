# Text extraction: MICoRe_FUSE_V3_Reviewed_Experimental_Supplement.pdf

Source ID: libfile_1b7a1e006bb48191851d199ae9431dfd. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 14>
 MICoRe-FUSE: Supplementary Research Record, Reproducibility
          Audit and Historical Numerical Evidence
                                    Anonymous Authors
                                 Withheld for anonymous review




Abstract
This supplemental research dossier inventories the recovered MICoRe research sequence,
distinguishes saved notebook executions from manuscript-reported aggregates, reproduces
numerical summaries from archived CSVs, and documents new independent-world full PAPER-
mode synthetic re-executions including the original N11 twelve-world mechanism-localization
protocol. Historical and newly generated evidence are kept separate. No authentic physical
benchmark has been executed, and a defensible fusion-specific gain has not been established.
Manuscript status: 6 November 2026.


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
    Newly executed (E). An independently rerun V3 calculation with frozen source hashes,
known PAPER settings, per-world outputs and evaluation-only truth; separate from the prior
collected archive.
    Missing (X). No valid output was found in the recovered records; a named notebook,
intended experiment, or promised result does not count as execution.
    AUPRC measurements from different tasks, label definitions, training splits, and prevalence
distributions cannot be pooled or ranked against one another. The older KG publication
support-AUPRC is a per-mechanism localization endpoint, while the completed early FUSE
study evaluates whether any mechanism was intervened upon at the sample level. No
historical aggregate is inserted into V3 primary results.
<PARSED TEXT FOR PAGE: 2 / 14>
2. Research development history: all distinct stages
2.1. Original learned graph, H, CH/CIR and definitive v2
    The early MICoRe learned-graph quick run (seed 11, 1800 samples, 18 epochs) gave MCC
0.3922, intervention F1 0.667, and graph F1 0. Alternative VAE and iVAE MCC values
were 0.4214 and 0.4862; noMI, noDAG and noEnvEncoder MICoRe MCC values were 0.4392,
0.3902, and 0.4032. The learned graph did not recover the expected structure.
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


                                              2
<PARSED TEXT FOR PAGE: 3 / 14>
3. Historical MICoRe-KG ten-seed manuscript record
3.1. All reported baseline aggregates

Table 1: MICoRe-KG publication manuscript Table 1; transcribed, not independently regenerated. AUPRC
denotes mechanism-level support localization. “NR” = not reported.
 Method                      MCC          AUPRC        Non-anchor AUPRC               IRA       Strength corr.           ECE
 MICoRe-KG            0.811 ± 0.074   0.559 ± 0.210           0.547 ± 0.192   0.602 ± 0.213     0.717 ± 0.161    0.259 ± 0.112
 ControlAE            0.714 ± 0.092   0.380 ± 0.096           0.421 ± 0.137   0.363 ± 0.125     0.752 ± 0.132    0.389 ± 0.044
 VAE                  0.558 ± 0.070   0.405 ± 0.106           0.449 ± 0.128   0.451 ± 0.126     0.703 ± 0.160    0.298 ± 0.035
 iVAE                 0.460 ± 0.055   0.191 ± 0.006           0.199 ± 0.012   0.249 ± 0.061     0.644 ± 0.183    0.719 ± 0.004
 Residual surprise    0.714 ± 0.092   0.375 ± 0.096           0.415 ± 0.133   0.410 ± 0.123               NR     0.441 ± 0.009
 Oracle-Z+CIR         1.000 ± 0.000   0.990 ± 0.004           0.986 ± 0.006   0.994 ± 0.002     0.971 ± 0.035    0.023 ± 0.012




3.2. All ten reported MICoRe-KG seed values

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


3.3. Reported inferential tests, graph, sample-size and support-size diagnostics
    The manuscript reported paired Wilcoxon and Holm-corrected comparisons against VAE,
iVAE, ControlAE and residual surprise. These tests could not be independently reproduced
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

                                                              3
<PARSED TEXT FOR PAGE: 4 / 14>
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
<PARSED TEXT FOR PAGE: 5 / 14>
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
<PARSED TEXT FOR PAGE: 6 / 14>
4.1. Primary sample-level binary intervention detection: per seed and regime

                    Table 4: Archived binary AUPRC by seed, novel regime
                    and method. Values are transcribed from the archived
                    binary benchmark CSV (06_inductive_benchmark, per-
                    seed per-regime metrics). The joint–independent differ-
                    ence is descriptive; do not treat nine nested evaluations
                    as nine independent world draws.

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




                                                         6
<PARSED TEXT FOR PAGE: 7 / 14>
4.3. Exchangeable and shifted controls: all twenty-five paired trials

                  Table 6: Every archived conformal null-test trial. Each
                  uses 180 calibration and 180 test-control samples, nominal
                  α = 0.10.

                Trial   Exchangeable alarm rate    Shifted-control alarm rate
                   0                      0.0722                        0.2833
                   1                      0.0444                        0.3056
                   2                      0.0722                        0.2556
                   3                      0.0667                        0.2944
                   4                      0.0722                        0.2444
                   5                      0.1222                        0.2833
                   6                      0.1167                        0.3556
                   7                      0.1056                        0.3111
                   8                      0.0722                        0.2778
                   9                      0.1278                        0.3389
                  10                      0.0444                        0.3500
                  11                      0.1056                        0.2889
                  12                      0.1000                        0.2889
                  13                      0.0778                        0.2111
                  14                      0.0944                        0.3778
                  15                      0.1167                        0.3167
                  16                      0.1333                        0.4000
                  17                      0.1611                        0.3000
                  18                      0.0667                        0.2833
                  19                      0.1167                        0.3222
                  20                      0.1000                        0.3333
                  21                      0.0889                        0.2500
                  22                      0.1500                        0.3111
                  23                      0.1111                        0.2944
                  24                      0.1111                        0.3167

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
<PARSED TEXT FOR PAGE: 8 / 14>
5. Execution inventory, archival boundaries and source maps
5.1. Twenty recovered historical notebook files
    The historic archive preserves twenty unique notebook files (ten with saved executions). It
also includes 57 extracted HTML result tables and 28 saved figures. There are no saved cell
error outputs in the ten executed versions, but saved execution and paper-scale evaluation
are different concepts.
                     Table 7: Notebook execution inventory from recovered historical
                     archive, including unexecuted sources.

 Notebook                                                                  Code Executed Outputs Errors
 00_Evidence_Arithmetic_Audit.ipynb                                            5          0         0       0
 MICoRe_ARM_5seed_validation_executed.ipynb                                   17         17        21       0
 MICoRe_ARM_FINAL_verified.ipynb                                              16          0         0       0
 MICoRe_ARM_FINAL_verified_executed.ipynb                                     16         16        12       0
 MICoRe_CIR_oracle_first.ipynb                                                17          0         0       0
 MICoRe_CIR_oracle_first_executed.ipynb                                       17         17        13       0
 MICoRe_Diagnostics_and_FullRun_Gate.ipynb                                    23          0         0       0
 MICoRe_FINAL_definitive_v2.ipynb                                             24          0         0       0
 MICoRe_FINAL_definitive_v2_executed.ipynb                                    24         24        18       0
 MICoRe_H_research_notebook.ipynb                                             23          0         0       0
 MICoRe_H_research_notebook_executed.ipynb                                    23         23        22       0
 MICoRe_KBS_ADVANCED.ipynb                                                    22          0         0       0
 MICoRe_KBS_ADVANCED_executed.ipynb                                           22         22        18       0
 MICoRe_KBS_PUBLICATION_MASTER.ipynb                                          29          0         0       0
 MICoRe_KBS_PUBLICATION_MASTER_executed.ipynb                                 29         29        25       0
 MICoRe_KBS_anchor_final_executed.ipynb                                       12         12        10       0
 MICoRe_RS_residual_separable_representation.ipynb                            21          0         0       0
 MICoRe_RS_residual_separable_representation_executed.ipynb                   21         21        16       0
 MICoRe_full_experiment_suite.ipynb                                           19          0         0       0
 MICoRe_full_experiment_suite_executed.ipynb                                  19         19        22       0


5.2. Nine FUSE prototype notebooks
5.3. V3 notebooks N10–N21 and evidence gates
     The twelve independent V3 notebook sources and common core are preserved in the V3 archive. The
frozen core declares five development seeds and twenty disjoint PAPER seed values. N11 selects the first
twelve from that twenty-seed PAPER pool in its current full-run configuration. Local SMOKE pass is not a
full scientific result. The table below records what was present in the previously recovered archive before the
new PAPER re-execution; the new independent execution evidence and completed N21 master freeze are
documented in the appended new study section.

                     Table 9: V3 notebook roles and PRE-RE-EXECUTION evidence
                     status; later synthetic PAPER executions are described in the
                     appended audit.

  ID         Planned experiment                                                    Recovered status
  N10        Strict leakage and split-protocol canaries                     SMOKE; PAPER guard
                                                                            available
  N11        Primary twelve-seed mechanism-localization baseline comparison PAPER outcomes absent


                                                      8
<PARSED TEXT FOR PAGE: 9 / 14>
  ID         Planned experiment                                                   Recovered status
  N12        Strong internal baselines and negative controls                      SMOKE only
  N13        Dimension, data size, runtime                                        SMOKE only
  N14        Expert graph edge corruption and candidate weighting                 SMOKE only
  N15        Correlated source error; MCAR/MAR/MNAR masks                         SMOKE only
  N16        Intervention effect, compliance, and multi-target stress             SMOKE only
  N17        Calibration and shifted-null failure                                 SMOKE only
  N18        Disjoint inductive support/query by k                                SMOKE only
  N19        Strict authentic paired-physical data adapter                        BLOCKED: no validated
                                                                                  data
  N20        Isolated synthetic oracle graph and mechanism diagnostics            SMOKE only
  N21        Master evidence freeze, paired tests, plotting and hashes            SMOKE; PAPER data
                                                                                  absent


6. Threats to validity and required publication evidence
    Statistical power: primary V3 mechanism-level experiment with at least ten untouched independent
worlds, fixed across methods, full per-sample predictions, calibration observations, performance confidence
intervals and adjusted testing.
    Baseline fairness: a full-feature logistic model must receive the same weak anchor regime supervision and
identical splits as the fusion head; negative controls must isolate the graph, anchors and source dependence.
    Causal semantics: the current synthetic design maps channels to mechanisms by construction; it does
not prove nonlinear latent identification from arbitrary images.
    Historical transduction: prior KG representation fitting used non-anchor observations and true-latent
evaluation alignment before a residual diagnostic; transfer claims must not be inherited.
    Real data: Causal Chambers/PRONTO provide genuine modalities but no validated paired mechanism-
response dataset is loaded here; study-specific experimental target labels cannot be substituted without
review for samplewise compliance support.
    Conformal guarantee: the empirical shifted-control false alarm of 30.4% contradicts blanket OOD
calibration.
    Code provenance: original project repository history may describe an older NOTEARS-style learned-
graph model, not the current FUSE V3 notebook implementation. Version-lock before release.


7. Source archives, reproducibility and integrity
    The companion evidence ZIP contains the recovered historical KG notebooks/tables/figures, the nine
completed FUSE prototype notebooks and raw CSVs, the original anonymous Elsevier working draft, the
original KG Overleaf package, and the V3 source notebooks. The new manuscript source and this supplement
have additional regenerated figures and an independent arithmetic recheck JSON. Source archives remain
separate instead of merging incompatible experiments into fabricated single protocols. The new N11 per-
sample prediction CSVs, companion manifests and frozen source hashes permit full table regeneration. Before
publication, verify external causal baselines, physics-source licenses, genuine paired-source mechanism labels,
and author declarations.




                                                      9
<PARSED TEXT FOR PAGE: 10 / 14>
Table 8: Completed local CPU prototype stages (each contains saved executed notebook code and outputs).
ID        Primary investigation                                                         Evidence
01        Leakage guards, group separation and truth-label tests                        Prototype
                                                                                        PASS
02        Paired nonlinear structural simulator and MCAR masks                          Prototype
                                                                                        PASS
03        Anchor-only cross-view coordinate matching                                    Prototype
                                                                                        PASS
04        Joint Gaussian residual mixture and missing-view marginal                     Prototype
                                                                                        PASS
05        Finite expert DAG candidate ensemble, d = 8                                   Prototype
                                                                                        PASS
06        Binary any-intervention comparison, three seeds × three regimes               Prototype
                                                                                        PASS
07        Source loss and correlated nuisance grid, one seed                            Prototype
                                                                                        PASS
08        Conformal control-null Monte Carlo under shift                                Prototype
                                                                                        PASS
09        Wrong-graph ensemble negative-control test                                    Prototype
                                                                                        PASS




                                                  10
<PARSED TEXT FOR PAGE: 11 / 14>
8. New full PAPER-mode re-execution record (6 November 2026)
Evidence status E—Executed with frozen core: the original MICoRe-FUSE V3 model and synthetic
generator were not edited for the N11 main benchmark. A separate memory-bounded executor ran the
original N11 protocol, fixed 12 seed set, exact model and method list. Each source run has one result CSV,
one compressed prediction CSV with actual evaluation-only sample-mechanism truth, split/graph checksums
and a manifest. Subsequent redesigned baselines and diagnostics are classified post-review exploratory; they
do not constitute a preregistered N11 method.

8.1. All twelve seed-level primary N11 mechanism scores

                     Table 10: Frozen N11: samplewise true mechanism support eval-
                     uated from the unchanged core. Every seed has 900 intervention-
                     regime plus 900 control query rows with d = 8.

              Seed FUSE AP Weak AP Joint AP Indep. AP FUSE IRA Pos. prevalence
              1009      0.6584       0.6822   0.5432        0.5330       0.8008            0.0812
              1013      0.6319       0.6221   0.5008        0.4997       0.7802            0.0827
              1019      0.6046       0.6230   0.4958        0.5014       0.8058            0.0808
              1021      0.6447       0.6285   0.5019        0.5009       0.8068            0.0819
              1031      0.6088       0.6030   0.4945        0.4968       0.8028            0.0820
              1033      0.6609       0.6701   0.5462        0.5502       0.8327            0.0825
              1039      0.6405       0.6373   0.5316        0.5291       0.7967            0.0828
              1049      0.6167       0.6011   0.5143        0.5001       0.7771            0.0824
              1051      0.6223       0.5767   0.5263        0.5151       0.7617            0.0830
              1061      0.5986       0.6099   0.4787        0.4737       0.7899            0.0817
              1063      0.5931       0.5805   0.4594        0.4623       0.7652            0.0824
              1069      0.6070       0.5908   0.4912        0.4982       0.7672            0.0819


8.2. Post-review twenty-world matched-feature ablations

                     Table 11: Mechanism AUPRC with identical weak environment-
                     level supervision: original joint LLR, independent LLR, no LLR,
                     HGB on identical residual features, HGB on early-concatenated
                     raw channels. These are exploratory comparisons.

             Seed Joint LLR head Indep. LLR head No LLR head HGB features HGB raw
             1009           0.6584             0.6586           0.6584            0.6380    0.5922
             1013           0.6319             0.6322           0.6322            0.5870    0.5298
             1019           0.6046             0.6042           0.6039            0.5834    0.5997
             1021           0.6447             0.6446           0.6447            0.5985    0.5673
             1031           0.6088             0.6084           0.6080            0.5854    0.6124
             1033           0.6609             0.6608           0.6611            0.6296    0.6196
             1039           0.6405             0.6408           0.6407            0.6216    0.6286
             1049           0.6167             0.6168           0.6171            0.5908    0.5338
             1051           0.6223             0.6224           0.6225            0.6029    0.4639
             1061           0.5986             0.5985           0.5988            0.5822    0.5090
             1063           0.5931             0.5933           0.5931            0.5550    0.5384
             1069           0.6070             0.6074           0.6075            0.5677    0.5115
             1087           0.6199             0.6198           0.6198            0.6093    0.5770
             1091           0.6080             0.6082           0.6080            0.5902    0.5157


                                                       11
<PARSED TEXT FOR PAGE: 12 / 14>
             Seed Joint LLR head Indep. LLR head No LLR head HGB features HGB raw
             1093            0.5917             0.5916          0.5917            0.5721      0.5094
             1097            0.6067             0.6067          0.6062            0.5790      0.5234
             1103            0.6067             0.6067          0.6068            0.5689      0.5498
             1109            0.6087             0.6086          0.6084            0.5776      0.5365
             1117            0.6085             0.6091          0.6093            0.5797      0.5248
             1123            0.6245             0.6243          0.6246            0.5947      0.5709


8.3. Direct-child leakage: all evaluated parent–child edges

                     Table 12: Each parent-only intervention has full compliance and
                     strength 3.5. A child is not directly intervened on. False-alarm frac-
                     tions are relative to control-derived child-specific 99th percentiles.
                     Oracle evaluation is diagnostic only.

           World Parent Child Correct graph FPR One deleted edge FPR Oracle latent FPR
               11       1      2                 0.008                    0.070                  0.008
               11       1      3                 0.028                    0.053                  0.017
               11       1      6                 0.017                    0.223                  0.015
               23       1      2                 0.020                    0.083                  0.017
               23       1      6                 0.005                    0.058                  0.003
               37       2      4                 0.020                    0.117                  0.018
               37       2      5                 0.100                    0.158                  0.010
               37       2      6                 0.005                    0.073                  0.010
               41       4      5                 0.010                    0.058                  0.013
               41       4      7                 0.007                    0.042                  0.007
               53       2      3                 0.020                    0.098                  0.015
               53       2      5                 0.015                    0.103                  0.007
               53       2      6                 0.005                    0.043                  0.005


8.4. Full V3 program status after local CPU re-execution
     The tests N10, N12–N18 and N20 were run directly from their original code cell 3, by importing a SHA-
verified unchanged core into isolated processes. This executes the computational experiment specification but
not the original Jupyter front-end/bootstrap/download cells. N11 was executed by a streaming equivalent to
avoid retaining all per-sample records in memory simultaneously. The strict real-data adapter N19 cannot
produce evidence without authentic verified physical measurements, and N21 can aggregate and freeze
synthetic results without implying physical journal readiness.
     The original historical KG ten-seed seed rows remain manuscript-transcribed, while all new N11 predictions
have been regenerated with the explicitly supplied V3 source. No historical model weights are silently reused.

8.5. N13: aggregated synthetic stress sensitivity
Mean AUPRC pooled across the *other experimental settings* for the corresponding dimension d; these
descriptive averages are not a single controlled causal effect. Complete condition-wise rows are in the
accompanying CSV.

8.6. N14: aggregated synthetic stress sensitivity
Mean AUPRC pooled across the *other experimental settings* for the corresponding requested graph edits;
these descriptive averages are not a single controlled causal effect. Complete condition-wise rows are in the
accompanying CSV.



                                                      12
<PARSED TEXT FOR PAGE: 13 / 14>
Table 13: Re-execution inventory, separated from historical archive status. Each completion state is verified
by an output manifest rather than inferred from notebook source alone.
ID          Task                                                                    As executed
N10         Leakage canary gates                                                    Executed, source+CSV
N11         Primary 12 worlds                                                       Executed, source+CSV
N12         Baselines / negative controls                                           Executed, source+CSV
N13         Dimension and train size                                                Executed, source+CSV
N14         Wrong expert graphs                                                     Executed, source+CSV
N15         Missingness / source correlation                                        Executed, source+CSV
N16         Compliance / effect / targets                                           Executed, source+CSV
N17         Calibration / shift                                                     Executed, source+CSV
N18         Support adaptation                                                      Executed, source+CSV
N19         Physical paired data                                                    Not run: real data absent
N20         Graph-oracle diagnostic                                                 Executed, source+CSV
N21         Aggregate/freeze                                                        Executed, source+CSV




                          Dimension d     FUSE     Weak LR      Joint   Independent
                          4               0.7452      0.7344   0.6385        0.6383
                          8               0.6166      0.5923   0.4986        0.4975
                          12              0.5369      0.4985   0.4252        0.4205
                          16              0.4738      0.3875   0.3639        0.3598




                            Graph edits    Expert DAG       Graph mix   No graph
                            0                      0.4634      0.4593      0.3472
                            1                      0.4602      0.4559      0.3472
                            2                      0.4449      0.4410      0.3472
                            4                      0.4440      0.4407      0.3472
                            6                      0.4380      0.4363      0.3472




                                                      13
<PARSED TEXT FOR PAGE: 14 / 14>
8.7. N15: aggregated synthetic stress sensitivity
Mean AUPRC pooled across the *other experimental settings* for the corresponding requested mask rate;
these descriptive averages are not a single controlled causal effect. Complete condition-wise rows are in the
accompanying CSV.

                          Missing rate   FUSE     Weak LR     Joint   Independent
                          0.0            0.6130     0.5942   0.5009         0.4994
                          0.2            0.5429     0.5105   0.4863         0.4696
                          0.45           0.4932     0.4367   0.4865         0.4597
                          0.7            0.4746     0.3947   0.4897         0.4673



8.8. N16: aggregated synthetic stress sensitivity
Mean AUPRC pooled across the *other experimental settings* for the corresponding intervention compliance;
these descriptive averages are not a single controlled causal effect. Complete condition-wise rows are in the
accompanying CSV.

                          Compliance     FUSE     Weak LR     Joint   Independent
                          0.2            0.3742     0.3707   0.3246        0.3236
                          0.4            0.4523     0.4474   0.3928        0.3915
                          0.6            0.5047     0.4987   0.4403        0.4387
                          0.8            0.5456     0.5389   0.4782        0.4765
                          1.0            0.5803     0.5734   0.5115        0.5096




                                                    14

