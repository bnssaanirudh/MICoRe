# Text extraction: MICoRe_FUSE_10_Page_Proposal.pdf

Source ID: libfile_b59f372a0ce88191a9d7f8e95ac16db3. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 10>
MICoRe-FUSE                                                   Research dossier | Proposal and progress

RESEARCH PROPOSAL AND PROGRESS REPORT
Causal machine learning and information fusion

MICoRe-FUSE: Graph-guided multisource residual
fusion for causal intervention localization under
graph and measurement uncertainty
Badampudi Agasthya Anirudh (23MID0054)1
1 School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, India

Project guide and team: to be confirmed                                    Evidence cutoff: 27 Nov 2026

Abstract. Background: Identifying the mechanism directly perturbed in a multisensor system is
harder than detecting an abnormal sample. Methods: MICoRe-FUSE uses paired mechanism-
indexed views, graph-guided residuals, weak anchors and covariance-aware scoring. Progress: A
November 6 manuscript records a 12-world synthetic study with mechanism AUPRC 0.6240 ±
0.0231 versus 0.6188 ± 0.0327 for matched logistic regression (paired gain 0.0052, 95% interval
[−0.0049, 0.0157]). Twenty-world ablations do not establish a covariance-specific benefit. Later
conversation summaries report V4A synthetic gains and V4B physical Causal Chambers results
that trail early-fusion logistic regression; raw V4 packages remain unavailable here. The proposed
continuation targets identifiability, graph robustness, matched supervision and authentic paired data.
Conclusion: The project has a substantial synthetic research foundation but requires a defensible
incremental contribution and real-data confirmation before submission.
Keywords: Causal intervention localization; residual fusion; graph uncertainty; weak supervision;
calibration; multisensor learning
Highlights
• A 12-world matched-supervision result is available, with uncertainty including zero gain.
• Historical KG and FUSE endpoints are separated; no diffusion-language-model metrics are
  pooled.
• Later V4 physical results are conversation-reported, not independently reproduced.


1 Introduction                                         1.1 Report scope

                                                       This report covers causal MICoRe-FUSE.
                                                       RepairScope-X is a separate diffusion-language-
                                                       model project. The 6 November manuscript
Multisensor anomaly detection can signal a
                                                       anchors archived evidence; later V4 summaries
changed process without locating the directly
                                                       are labeled as conversation-reported.
perturbed mechanism. Downstream variables
respond to upstream interventions, creating a
practical distinction between anomalous ob-
servations and causal localization. Structural
causal models provide a language for this dis-
tinction [1, 2].



VIT Vellore | 2 December 2026                                                                    1 / 10
<PARSED TEXT FOR PAGE: 2 / 10>
MICoRe-FUSE                                                 Research dossier | Proposal and progress


2 Problem             definition           and       2.2 Questions and hypotheses

    aims                                             Question                   Required evidence

                                                     Does graph structure aid   Matched no-graph and
                                                     localization?              incorrect-graph controls
Let 𝑋 = (𝑋1 , . . . , 𝑋𝑑 ) denote mechanisms or-     Does joint fusion add      Matched independent
dered in a candidate directed acyclic graph 𝐺.       value?                     and removed-likelihood
An intervention modifies one or more condi-                                     controls
tional generating mechanisms. The objective          Are estimates robust to    Control-null shift,
is to recover a support vector 𝑧 ∈ {0, 1} 𝑑 , not    shift?                     coverage and false
                                  ∑
merely the binary indicator 1{ 𝑗 𝑧 𝑗 > 0}. Ob-                                  alarms
servations consist of paired views indexed by        Can physical data          Verified paired sensors
mechanism. The current method assumes that           support the task?          and interventions
this correspondence and a candidate graph are
supplied; it does not solve blind nonlinear causal   The primary hypothesis is that modeling de-
discovery.                                           pendencies can improve intervention support
                                                     ranking beyond matched independent scores.
2.1 Research objectives                              The current ablations do not yet support that hy-
1. Measure localization under controlled struc-      pothesis. A second hypothesis concerns graph
tural interventions and heterogeneous perturba-      robustness: uncertainty over edges may reduce
tions.                                               false downstream attribution, but must be com-
                                                     pared with simpler residual methods. The third
2. Separate the contribution of graph residuals,     concerns calibrated abstention under supported
anchors and covariance-aware pooling.                data conditions, rather than unconditional cov-
3. Establish robustness to missing views, graph      erage under shift.
misspecification and imperfect interventions.
                                                     2.3 Scope and deliverable
4. Develop uncertainty-aware outputs with ex-
plicit assumptions and abstention.                   A reproducible synthetic benchmark and honest
                                                     methodological audit are already meaningful
5. Reproduce the approach on a genuinely
                                                     outputs. A journal-grade Information Fusion
compatible physical benchmark.
                                                     submission requires physical validation and an
                                                     incremental fusion contribution that is stronger
                                                     than the current learned head. No target venue
                                                     acceptance is claimed.




VIT Vellore | 2 December 2026                                                                     2 / 10
<PARSED TEXT FOR PAGE: 3 / 10>
MICoRe-FUSE                                                 Research dossier | Proposal and progress


3 Related work and research                          3.3 Uncertainty and evaluation

    gap                                              Precision–recall analysis is appropriate for
                                                     sparse support labels [10]. Calibration met-
                                                     rics and modern reliability methods [11] are
                                                     relevant to the probabilistic head. Split con-
3.1 Causal representations                           formal methods [12] provide marginal guaran-
                                                     tees under exchangeability, while distribution
Identifiable nonlinear ICA and auxiliary-            shift may invalidate nominal calibration [13].
variable models [3, 4] show how assumptions          MICoRe-FUSE explicitly tests this limitation.
and environment information constrain latent
recovery. Invariance methods [5] use stability
across environments, while interventional bio-       Prior approach           Gap addressed by
                                                                              study
logical data [6] illustrate the difference between
observational dependence and experimentally          Invariant prediction     Mechanism localization,
perturbed mechanisms. Differentiable DAG                                      not just stable prediction
learning [7] and causal representation learn-        Latent ICA               Explicit indexed-sensor
ing [2] motivate graph-aware analysis but do not                              assumptions
guarantee the correctness of a supplied graph.       Joint Gaussian scoring   Matched test of fusion
                                                                              increment
3.2 Multisource fusion                               Conformal inference      Shift-aware false-alarm
Canonical correlation [8] provides a transparent                              audit
paired-view baseline. Covariance shrinkage [9]
helps stabilize dependence estimates when fea-       3.4 Novelty position
tures are correlated and sample sizes are limited.
These are established ingredients; merely con-       The proposed continuation is an identifiability-
catenating them with a learned classifier is not     aware, graph-robust fusion and localization ap-
sufficient evidence of novelty. A fair test must     proach. Existing evidence shows that learned
equalize labels, parameters, train/validation in-    residual features are useful but does not isolate
formation and view availability.                     covariance-aware fusion as their cause. The
                                                     planned contribution must be compared with
                                                     standard attribution, residual and multiview
                                                     methods. A null result would narrow the claim
                                                     to a systematic audit of graph-guided diagnostic
                                                     failure modes.




VIT Vellore | 2 December 2026                                                                    3 / 10
<PARSED TEXT FOR PAGE: 4 / 10>
MICoRe-FUSE                                               Research dossier | Proposal and progress


4 Materials and methods                             4.3 System architecture

                                                               Paired indexed measure-
                                                              ments and candidate graph

4.1 Data and splitting                                    Control-fitted mechanism residuals

Dataset / cohort         Role                                   Weak anchors and view-
                                                                 specific likelihoods
Historical KG            Archival context, not
simulations              pooled
                                                                Covariance-aware score
FUSE prototype           3 seeds; binary presence               and learned fusion head
V3 N11                   12 independent
                                                                 Support ranking, cali-
                         synthetic worlds
                                                                 bration and abstention
Matched ablation         20 worlds; fusion
                         feature isolation          Figure 1: Conceptual research workflow; proposed
                                                    extensions are not execution evidence.
Physical N19             Unexecuted at V3 freeze

                                                    Training uses controls and permitted weak an-
The frozen N11 design uses eight mechanism di-
                                                    chors. Validation tunes decisions; calibration
mensions, 1,200 control-training samples, 400
                                                    and query are disjoint. Graph and matching in-
per anchor, 400 validation controls, 600 calibra-
                                                    formation must not use query truth. Historical
tion controls, 128 unlabeled support samples
                                                    oracle and transductive experiments are marked
and 900 intervention plus 900 control query
                                                    separately.
samples per world. Actual mechanism-positive
prevalence is measured, not assumed equal to
the 1:1 sample-level query balance. Group iden-
tifiers, seeds and truth access must be frozen
before scoring.

4.2 Physical benchmark gate

Causal Chambers or industrial process data are
candidates only. Selection requires aligned
views, direct intervention labels, known timing
and independent operating runs. A dataset
without this correspondence cannot establish
the current localization claim.




VIT Vellore | 2 December 2026                                                                  4 / 10
<PARSED TEXT FOR PAGE: 5 / 10>
MICoRe-FUSE                                                          Research dossier | Proposal and progress


5 Mathematical formulation                                    5.3 Proposed V4 robust extension

                                                              For a graph ensemble G with prespecified
                                                              weights 𝜋𝑔 , compute graph-specific localiza-
                                                              tion probabilities 𝑝 𝑗 (𝑔) and aggregate 𝑝¯ 𝑗 =
5.1 Graph residuals                                           ∑
                                                                𝑔 𝜋 𝑔 𝑝 𝑗 (𝑔). A graph sensitivity score may use
For a view 𝑣, fit a control conditional predictor             the weighted variance:
 𝑓 𝑗,𝑣 using parents pa𝐺 ( 𝑗) and form a standard-
                                                                               ∑︁
ized residual:                                                          𝑢𝑗 =         𝜋𝑔 ( 𝑝 𝑗 (𝑔) − 𝑝¯ 𝑗 ) 2 .     (3)
                                                                               𝑔∈G
                    𝑥 𝑗,𝑣 − 𝑓 𝑗,𝑣 (𝑥 pa𝐺 ( 𝑗),𝑣 )             The aggregation is a proposal, not a verified
          𝑟 𝑗,𝑣 =                                   .   (1)
                            𝜎 𝑗,𝑣 + 𝜖
                            b                                 V4 implementation. Robust ranking should
This schematic formulation describes the di-                  be evaluated against single-graph and graph-
agnostic idea; the exact fitted functions and                 free alternatives. Graph weights must not be
normalization must follow the archived imple-                 estimated on test outcomes.
mentation. If an edge is absent from 𝐺, a
downstream response can be assigned to the                    5.4 Control-null calibration
wrong mechanism. Graph errors are therefore                   For an exchangeable calibration control set with
not a cosmetic perturbation.                                  𝑛 scores 𝑆𝑖 , an upper-tail conformal p-value for
                                                              a new score 𝑆 is
5.2 Dependence-aware fusion
                                                                                         ∑
For paired residual vector 𝑟 𝑗 , a candidate                                      1+        𝑖 1{𝑆𝑖 ≥ 𝑆}
                                                                         𝑝(𝑆) =                   .        (4)
covariance-shrunk control score is                                                      𝑛+1
                                                              If scores are comparable and exchangeable, this
                                                              controls marginal false-alarm probability at the
       𝑞 𝑗 = 𝑟 ⊤𝑗 [(1 − 𝜆)b
                          Σ 𝑗 + 𝜆𝐷 𝑗 ] −1𝑟 𝑗 ,          (2)
                                                              chosen level. It is not a per-mechanism family-
where 𝐷 𝑗 is a positive diagonal covariance es-               wise guarantee or a guarantee under a changed
timate. Under missing views, restrict both 𝑟 𝑗                control distribution. Separate calibration for
and the covariance to observed dimensions. A                  graph sensitivity and support ranking must be
matched independence score replaces the co-                   considered.
variance by its diagonal. The learned head com-
bines score and residual features using weak
labels. Removing or replacing 𝑞 𝑗 is the critical
ablation.




VIT Vellore | 2 December 2026                                                                                    5 / 10
<PARSED TEXT FOR PAGE: 6 / 10>
MICoRe-FUSE                                               Research dossier | Proposal and progress


6 Available experimental re-                       6.3 Stress tests and later V4 studies

    sults                                          The 20-world V3 ablations did not isolate a
                                                   covariance-specific gain. Deleting graph edges
                                                   caused downstream false alarms. Control-null
                                                   shift increased false alarms from 9.8% to 30.4%.
6.1 Original FUSE prototype
                                                   Later reported result                   AUPRC
Scoring method             AUPRC         AUROC
                                                   V4A primary synthetic (32 worlds)        0.9318
Joint residual                  0.9290    0.8337   V4A heavy-tail                           0.6309
Independent                     0.9283    0.8364   Heavy-tail matched filter                0.6666
View 1                          0.9167    0.8062   V4B physical full covariance             0.4659
View 2                          0.9144    0.7969   V4B early-fusion logistic                0.6532

These are archived three-seed binary any-          The 27 November conversation reports 290/290
intervention detection results, not the V3 lo-     V4A units, a 1.09 percentage-point improve-
calization endpoint. Mean positive prevalence      ment over joint matched filtering, a 6.71-point
was about 76.5 percent. Joint scoring improved     improvement over diagonal sparse recovery, and
AUPRC by only 0.0007 while AUROC was               1.37% downstream false positives. V4B reports
lower than independent scoring.                    7,200 physical samples (1,440 test). The raw
                                                   runs are not available here. The physical com-
6.2 V3 N11 mechanism localization
                                                   parator advantage of 0.1873 AUPRC motivates
                                                   redesign, not a claim of superiority. Cross-
Method                           Pooled AUPRC
                                                   version metrics must not be pooled.
Learned fusion head                       0.6240
Weak logistic comparator                  0.6188
Joint Gaussian                            0.5070
Independent Gaussian                      0.5050


Across 12 worlds the mean difference was
+0.0052, with world-bootstrap 95% interval
[−0.0049, 0.0157]. The interval includes zero;
superiority is not established.




VIT Vellore | 2 December 2026                                                                6 / 10
<PARSED TEXT FOR PAGE: 7 / 10>
MICoRe-FUSE                                                 Research dossier | Proposal and progress


7 Completed                      work       and      7.1 Evidence ledger

    progress audit                                   Milestone                   Status

                                                     KG archive                  Recovered; incomplete
                                                                                 raw logs
                                                     V3 prototypes and N11       Documented runs
Workstream                         Weight   Status
                                                     V3 ablations and stress     Documented runs
Research framing                     10%      90%    V4A synthetic               Conversation-reported
Synthetic benchmark                  15%      90%    V4B Causal Chambers         Conversation-reported;
V3 and V4A localization              20%      85%                                underperforms LR
Fusion-specific evidence             15%      40%    Physical run verification   Raw V4 package
Graph/shift stress tests             10%      80%                                pending
Physical validation                  15%      35%    Manuscript                  6 November draft
External baselines                   10%      45%
Paper packaging                       5%      65%    7.2 Interpretation

                                 ∑                   Synthetic development is substantial. The phys-
Weighted readiness: 66%.           𝑖 𝑤 𝑖 𝑠𝑖 /100,    ical result, if reproduced, is an informative neg-
where weights sum to 100 and scores are plan-
                                                     ative result: joint covariance does not automati-
ning judgments, not counts of finished experi-
                                                     cally beat simple feature fusion. The reported
ments.
                                                     V4 work advances the physical gate beyond
                                                     the earlier V3 plan, but raw verification and a
      Research framing
                                        90%
      Synthetic benchmark
                                                     credible fusion contribution remain necessary.
                                        90%
      V3 and V4A localization
                                        85%
      Fusion-specific evidence
                                        40%
      Graph/shift stress tests
                                        80%
      Physical validation
                                        35%
      External baselines
                                        45%
      Paper packaging
                                        65%

Figure 2: Subjective completion estimates against
the proposed endpoint.


Readiness is a weighted planning estimate, not
a measured fraction of finished experiments.




VIT Vellore | 2 December 2026                                                                       7 / 10
<PARSED TEXT FOR PAGE: 8 / 10>
MICoRe-FUSE                                                Research dossier | Proposal and progress


8 Proposed confirmatory ex-                         8.1 Statistical plan

    periments                                       For each independent world 𝑤, form 𝑑 𝑤 =
                                                    APfuse,w − APcomparator,w . Report the paired
                                                    mean and resample worlds, not correlated
                                                    sample–mechanism rows. Define a practical
                                                    improvement threshold before confirmation. If
Experiment               Primary comparison
                                                    a confidence interval includes zero, report the
E1 exact replay          N11 output hashes and      uncertainty. Avoid changing the primary end-
                         seed-level AP              point from localization to binary presence after
E2 graph error           True, deleted, added,      observing outcomes.
                         reversed, graph-free
E3 fusion isolation      Same labels;               8.2 Acceptance gates
                         joint/diag/removed
                                                    Ablation evidence must show an incremental
E4 identifiability       Anchor scarcity and
                                                    fusion effect with equal supervision and data.
                         compliance
                                                    Physical results must come from a locked split
E5 missingness           MCAR/MAR/MNAR
                                                    not used for checkpoint selection or graph tuning.
                         by mechanism
                                                    Calibration must state the relevant exchange-
E6 physical transfer     Run-disjoint matched
                                                    ability assumptions and show behavior under
                         baselines
                                                    violations. If these conditions fail, publish a
E7 calibration           Control-null coverage
                                                    narrower synthetic audit rather than a broad
                         and risk
                                                    causal-discovery claim.

Freeze primary outcome and seed set before          8.3 Reproducibility
model tuning. Record source and graph hashes,
                                                    Archive per-world predictions and labels, per-
group identifiers, training label budget, parame-
                                                    method configuration, model/checkpoint identi-
ter counts, missing-view pattern and compute.
                                                    fiers, environment lock, raw CSVs and a script
A physical study should include negative-control
                                                    reproducing every table. Clearly distinguish his-
intervals, label provenance and documented in-
                                                    torical numbers from rerun results and synthetic
tervention timestamps. Compare external SCM
                                                    from physical data.
attribution methods where their assumptions
match the task.




VIT Vellore | 2 December 2026                                                                  8 / 10
<PARSED TEXT FOR PAGE: 9 / 10>
MICoRe-FUSE                                                 Research dossier | Proposal and progress


9 Remaining                  work          and       Declarations
    roadmap

                                                     Acknowledgments. Project guide, collabora-
                                                     tors and final author order require confirmation.
Stage                Weeks    Exit evidence          Author contributions. The named student is
Evidence recovery    1–2      Source manifest        the proposal preparer; final contributions and
                              and canonical run      authorship must be confirmed.
                              ledger
                                                     Funding and conflicts. No project-specific
Matched fusion       3–5      Frozen baseline        funding or conflicts are established in the recov-
redesign                      and ablations
                                                     ered evidence; confirm prior to submission.
Graph and anchor     6–7      Independent-world
robustness                    diagnostics            Data availability. Public resource identifiers
                                                     and archived project materials are identified in
Physical data        8–10     Aligned data and
                              locked split           this report; exact manifests and release permis-
                                                     sions must be checked before sharing.
Confirmatory         11–12    Paired estimates
statistics                    and uncertainty        Informed consent. Not applicable to the de-
Paper and            13–14    Verified tables and    scribed synthetic, benchmark or simulated re-
supplement                    reproducible           search; reassess if human data are introduced.
                              bundle
                                                     Generative AI. ChatGPT assisted synthesis and
                                                     LaTeX formatting; AI-assisted development and
9.1 Expected outputs                                 manuscript work must be disclosed accurately
                                                     in the final submission.
A documented localization benchmark, transpar-
ent residual fusion baselines, a graph-sensitivity   Template. BookCalculus-inspired local LaTeX
evaluation, an honest calibration audit, and a       adaptation; no publisher certification. No publi-
physical validation study if the data gate passes.   cation or acceptance is implied.
The schedule is proposed, not a report of elapsed
work.

9.2 Discussion and conclusion

MICoRe-FUSE has progressed beyond a con-
ceptual proposal. It now has a multi-world
synthetic analysis and negative evidence that
challenges the original fusion rationale. The
next study should resolve the contribution rather
than merely improve the reported score. Infor-
mation Fusion remains the previously identified
target, conditional on demonstrating a relevant
advance.




VIT Vellore | 2 December 2026                                                                   9 / 10
<PARSED TEXT FOR PAGE: 10 / 10>
MICoRe-FUSE                                                        Research dossier | Proposal and progress


References                                                   Project evidence sources


 [1] J. Pearl. Causality: Models, Reasoning, and Infer-      Primary manuscript.           MICoRe_FUSE_
     ence. 2nd ed., Cambridge University Press, 2009.        V3_Reviewed_Revised_Elsevier_
 [2] B. Schölkopf et al. Toward causal representation        Manuscript.pdf, 6 November 2026. Abstract
     learning. Proceedings of the IEEE, 109(5), 612–         and frozen V3 design/results.
     634, 2021.
                                                             Supplement. MICoRe_FUSE_V3_Reviewed_
 [3] A. Hyvärinen, H. Sasaki and R. Turner. Nonlin-          Experimental_Supplement.pdf, 6 Novem-
     ear ICA using auxiliary variables and generalized       ber 2026. Evidence categories and historical
     contrastive learning. AISTATS, 2019.
                                                             archive.
 [4] I. Khemakhem et al. Variational autoencoders and
                                                             Historical audit. MICoRe_SECOND_PASS_
     nonlinear ICA: A unifying framework. AISTATS,
     2020.                                                   AUDIT_2026-10-22.md;       MICoRe_KG_
                                                             Complete_Research_Record.md. Archival
 [5] J. Peters, P. Bühlmann and N. Meinshausen. Causal       context.
     inference by using invariant prediction. JRSS B,
     78(5), 947–1012, 2016.                                  Recent project updates. Prior conversa-
                                                             tion, 27 November 2026: V4A synthetic and
 [6] K. Sachs et al. Causal protein-signaling networks
     derived from multiparameter single-cell data. Sci-      V4B Causal Chambers reported outcomes; raw
     ence, 308, 523–529, 2005.                               archives unavailable.

 [7] X. Zheng et al. DAGs with NO TEARS: Continuous          Limitation. No raw run replay was per-
     optimization for structure learning. NeurIPS, 2018.     formed. Later V4 results are conversation-
                                                             reported. Background references are selected,
 [8] H. Hotelling. Relations between two sets of variates.
     Biometrika, 28, 321–377, 1936.                          not a systematic full-text review.

 [9] O. Ledoit and M. Wolf. A well-conditioned esti-         Layout provenance
     mator for large-dimensional covariance matrices.
     J. Multivariate Analysis, 88, 365–411, 2004.            BookCalculus by texdrop (https://github.
                                                             com/texdrop/BookCalculus) inspired the
[10] T. Saito and M. Rehmsmeier. The precision-
     recall plot is more informative than the ROC plot       section rules, chapter palette and structured
     when evaluating binary classifiers on imbalanced        mathematical presentation; the original raw tem-
     datasets. PLOS ONE, 10, e0118432, 2015.                 plate could not be downloaded. This is a local
                                                             LaTeX adaptation, not the original textbook
[11] C. Guo et al. On calibration of modern neural
     networks. ICML, 2017.                                   class. The supplied sensing-replay passage is a
                                                             prose style reference only; it is not evidence for
[12] A. N. Angelopoulos and S. Bates. Conformal pre-
                                                             this project.
     diction: A gentle introduction. Foundations and
     Trends in Machine Learning, 16, 494–591, 2023.

[13] Y. Ovadia et al. Can you trust your model’s uncer-
     tainty? Evaluating predictive uncertainty under
     dataset shift. NeurIPS, 2019.




VIT Vellore | 2 December 2026                                                                          10 / 10

