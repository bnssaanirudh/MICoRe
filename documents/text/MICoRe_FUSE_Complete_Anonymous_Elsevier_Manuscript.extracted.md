# Text extraction: MICoRe_FUSE_Complete_Anonymous_Elsevier_Manuscript.pdf

Source ID: libfile_21c854e06e64819189fcdedb75e4b132. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 27>
MICoRe-FUSE: Uncertainty-Aware Multisource Causal
 Residual Fusion for Intervention Localization under
            Heterogeneous Perturbations
                            Anonymous Authors
              Affiliations withheld for anonymous manuscript review




Abstract
Recognizing a change in system behaviour does not establish which causal
mechanism was perturbed. This distinction is particularly important when in-
terventions exhibit sample-specific compliance, several noisy sources measure
the same underlying process, and supplied causal relationships are uncer-
tain. We investigate MICoRe-FUSE, a graph-guided, multisource residual
framework for intervention detection and mechanism localization. Its current
experimental workbench uses two paired, mechanism-indexed sensor views,
control-fitted structural residual regressions, hidden-target anchor matching,
and dependence-aware source scoring. A weakly supervised fusion head uses
control-versus-anchor regime membership without observing sample-level in-
tervention labels during fitting. Missing sources are handled by restricting
residual likelihoods to available components; graph alternatives and control-
only conformal calibration provide separate robustness diagnostics. In a
preliminary three-seed, three-regime synthetic evaluation, joint scoring at-
tained mean binary any-intervention AUPRC 0.9290, compared with 0.9283
for independent source scoring. The mean paired gain of 0.0007, positive in
only four of nine seed–regime pairs, does not demonstrate a substantive fusion
advantage. An exchangeable-control stress test yielded a 0.098 false-alarm
rate at nominal 0.10, rising to 0.304 under a deliberately shifted control
distribution. These observations concern intervention presence, not confirmed
mechanism localization. We describe a frozen twelve-notebook confirmatory
protocol targeting per-sample, per-mechanism support AUPRC, matched
controls, sensor and graph stresses, and authentic paired physical data. Full
paper-mode validation remains outstanding.
Keywords: causal intervention localization, multisource information fusion,
<PARSED TEXT FOR PAGE: 2 / 27>
causal mechanism residuals, uncertain expert graphs, incomplete sensor
measurements, conformal calibration

Manuscript status (6 November 2026): Anonymous working draft;
preliminary results and planned confirmatory analyses are deliberately distin-
guished. Not yet a submission-ready experimental article.

1. Introduction
    High-dimensional systems rarely present a single unambiguous signal of
an intervention. An industrial process may be observed through several
sensors, a biological mechanism through correlated measurements, and a
simulated causal environment through multiple nonlinear renderings. When
a distribution changes, a useful diagnostic system should distinguish the
occurrence of a change from its causal location. A high anomaly-detection
score can be compatible with either a correctly localized cause or a downstream
response to an intervention elsewhere in the system. In the latter case,
operational decisions based only on aggregate anomaly scores may target the
wrong component.
    Causal representation learning (CRL) seeks variables that correspond to
latent generative factors rather than arbitrary predictive features. Identifi-
cation results for nonlinear or intervention-based settings require carefully
stated assumptions about auxiliary variables, transformation families, in-
tervention targets and available views [1, 2, 3, 5]. Translating such results
into robust intervention diagnosis remains difficult. Recent evaluation on a
controlled physical system showed that several CRL methods failed even when
experimental conditions were designed to be favorable [8]. Thus, nominal
latent alignment or reconstruction quality alone should not be treated as
direct evidence of localization reliability.
    A further difficulty is heterogeneous response. A regime may specify an
actuator or intervention target, but each sample may respond with a different
probability, direction or magnitude. An intervention label at the environment
level is therefore not the same as a sample-level mechanism-response label.
Similarly, the availability of an expert causal graph need not imply that all
supplied edges are correct. Even with a correct graph, the residual evidence
from two sensors may be redundant, correlated, missing, or shifted by common
nuisance factors. A simple product of independent source likelihoods can
double-count shared noise.

                                      2
<PARSED TEXT FOR PAGE: 3 / 27>
    Our research trajectory began with a learned-graph MICoRe formulation
and progressed through alternative residual and anchor-based designs to
MICoRe-KG, which substituted a supplied graph for unreliable graph recovery.
The earlier MICoRe-KG manuscript reported promising aggregate synthetic
outcomes, but the recovered full publication execution evidence is incomplete,
and post-hoc use of true synthetic latents in residual alignment complicates
a purely inductive interpretation. These limitations motivated the current
MICoRe-FUSE line: rather than asserting general latent identifiability, we
ask whether graph-guided residual evidence from paired, mechanism-indexed
sensors provides measurable localization gains over simpler, fairly supervised
alternatives.
    The present paper documents recovered scientific evidence, an auditable
prototype and a falsifiable experimental program. It makes three deliberately
bounded contributions. First, we specify a multisource mechanism-level
scoring pipeline that preserves source dependence and explicit missing-view
masks. Second, we compare its preliminary synthetic detection behaviour
with independent and single-source alternatives, including negative results.
Third, we define confirmatory conditions under which a claimed mechanism-
localization gain could be warranted. The available evidence does not yet
support a final claim of improved mechanism localization or robustness on
real physical data.

2. Related work
2.1. Representation identifiability and interventional structure
    An important precursor to interpretable latent models is the identifiable
nonlinear independent-component/variational framework of Khemakhem et
al. [1], which clarifies the role of observed auxiliary variables. Multiview
CRL with partial observability has established identification guarantees under
explicit relationships between the views and underlying latent factors [2].
Intervention-based CRL has developed guarantees for unknown or uncoupled
intervention targets and for score-based recovery under linear and general
transformations [3, 4, 5]. These results do not transfer automatically to
the weaker observation setting studied here. Our current implementation
assumes that each sensor already exposes channels associated with causal
mechanism indices. It does not discover arbitrary aligned causal factors from
unstructured images.


                                      3
<PARSED TEXT FOR PAGE: 4 / 27>
   CITRIS uses image sequences and intervention information to learn tem-
porally grounded causal factors [6]. Because its input and supervision as-
sumptions differ from our paired, channel-indexed sensor simulator, numerical
comparisons to CITRIS without a protocol-matched implementation would
be misleading. We therefore regard official CRL implementations as future
conditional baselines rather than completed comparisons.

2.2. Residual attribution and mechanism-shift diagnosis
     Root-cause analysis in multivariate time series has been addressed by
methods that treat anomalies as perturbations of exogenous causal mech-
anisms. AERCA combines Granger causal discovery with exogenous-noise
deviation scores [10]; a strong comparison must therefore go beyond claiming
that residual-based localization is new. More generally, mechanism-shift iden-
tification and weakly supervised causal modeling have established substantive
results under their own assumptions [13, 11]. Our formulation is distinguished
at the evaluation-target level: the proposed output is a sample-by-mechanism
support score under multiple paired views, and its incremental value must be
shown against one-view, early-fusion, late-fusion and causal-diagnosis controls.
No such superiority is established by the present preliminary binary detector.

2.3. Graph uncertainty and multisource information fusion
    A supplied expert graph can be informative without being correct.
Bayesian methods for unknown soft interventions have treated structural
uncertainty explicitly [12]. The current FUSE graph candidates instead
receive heuristic validation weights; the resulting scores are not Bayesian
posterior probabilities. Likewise, dependence-aware sensor pooling and
incomplete-view likelihoods are established modeling tools. The scientific
question is whether these tools, in a causal-mechanism-indexed residual
system, add reproducible localization value beyond source concatenation,
supervised learning on the same anchors and independently scored views.
This requires careful matched controls and does not follow from attractive
architectural diagrams.

2.4. Recent knowledge-guided diagnosis and sensor-fusion competitors
    Industrial causal diagnosis already combines prior process knowledge with
learned graph structure, normal-state predictors and root-cause ranking. The
2026 knowledge-informed causal graph deviation network (KCGDN) learns
constrained invariant structure and diagnoses deviations in industrial data [18];

                                       4
<PARSED TEXT FOR PAGE: 5 / 27>
EasyRCA also performs root-cause analysis using a supplied normal-regime
causal graph and changes in direct effects [16]. These methods make a broad
“causal graph + residual root-cause analysis” novelty claim untenable. Their
targets and input protocols differ from our per-sample mechanism-response
formulation, so an external comparison needs an agreed diagnostic endpoint.
    Recent sensor-fusion research also addresses several components that one
might mistakenly treat as unique to FUSE. Yu et al.’s multi-channel graph-
guided fault framework (MSGFD) addresses heterogeneous multi-channel
rotating-machinery inputs using multiple learned graph topologies [19]; a
related correlation-adaptive framework (MSCAF) combines source-reliability
measures and uncertainty weighting [20]. Channel-adaptive generative graph
fusion is another strong recent alternative [21]. These papers do not validate
the present FUSE intervention-localization claim, but they set a demanding
empirical standard: source-aware ablation, strong learned-fusion comparators,
realistic source heterogeneity and uncertainty-quantified results. Fusion itself
is an existing research area; our potential contribution is an experimentally
verified, narrowly specified mechanism-indexed residual localization gain under
known graph and sensor assumptions.

2.5. Physical experimental benchmarks
    The Causal Chambers platform provides manipulated physical systems
with measured variables and documented experimental conditions [7]. The
later optical-system sanity check found substantial gaps between CRL theory
and practical recovery [8]. These works justify a genuine physical benchmark,
but publicly available images and sensor measurements do not by themselves
guarantee samplewise synchronization, interchangeable mechanism semantics
or labels indicating whether an individual sample complied. Such prerequisites
must be verified before the current simulator-trained model can be evaluated
or described as real multisensor fusion.

2.6. Conformal uncertainty and distribution shift
    Split-conformal rank calibration provides finite-sample coverage or testing
statements when its exchangeability requirements and score-fitting restric-
tions hold [9]. Here, conformal ranks are used only for a global control-null
alarm from fixed mechanism scores. We do not assert calibrated response
probabilities, mechanism-conditional error guarantees during interventions,
or distribution-free protection under shifted instruments. Conformal anomaly
detection remains a substantial existing literature [14].

                                       5
<PARSED TEXT FOR PAGE: 6 / 27>
3. Complete research trajectory and lessons
    The present FUSE design follows a sequence of documented failures and
partial successes; Table 1 preserves their scientific status. Values are drawn
from different simulation settings and cannot be interpreted as successive
improvements on one benchmark. In particular, an oracle experiment may
show what is possible with true mechanism coordinates while saying little
about identification from raw observations. Small-scale KBS tests and the
later KG manuscript were not comparable in size or evaluation regime.

Table 1: Historical MICoRe development. These values are not a shared benchmark and
are not directly ranked across rows. “Executed” denotes recovered notebook outputs; KG
ten-seed aggregate values are from the historical manuscript and supplement.
Stage           Selected documented result       Main scientific lesson and evidence type
Original        MCC 0.3922, graph F1 0           One-seed executed quick run; unstable
learned graph                                    causal graph recovery.
MICoRe-H        Support AUPRC 0.2173,            One-seed executed quick run; readiness
                MCC 0.5632                       gates failed.
MICoRe-CH       Support AUPRC 0.2562;            One-seed executed smoke run; edge gates
                graph F1 0.6667                  nearly uniform and deintervention MMD
                                                 worsened.
Oracle CIR      Support AUPRC 0.9962             One-seed oracle-latent/graph experiment;
                                                 mechanism inference easier with true coor-
                                                 dinates.
Definitive v2
            Best    integrated    quick          One-seed variant-dependent result; oracle
            AUPRC 0.5315                         AUPRC 0.9925.
MICoRe-RS   Integrated AUPRC 0.1867;             One-seed negative result; residual-separable
            graph F1 0                           design inadequate.
MICoRe-     Five-seed AUPRC 0.7019 ±             Representation-stage result; learned-graph
ARM         0.2036                               F1 still 0.
KBS anchor Three-seed        all-regime          Small synthetic test; not verified fully in-
prototype   AUPRC 0.9446 ± 0.0303                ductive transfer.
MICoRe-KG   Reported ten-seed support            Historical article/supplement only; full
            AUPRC 0.559 ± 0.210                  paired baseline logs missing.
FUSE proto- Binary detection AUPRC               Three-seed, nine regime units; fusion supe-
type        0.9290                               riority not demonstrated.
FUSE V3     N10–N21 code/smoke tests             Reserved full mechanism-level PAPER
            prepared                             study not recovered.


    The original NOTEARS-style learned-graph direction [17] was later re-
stricted to a supplied graph after unstable quick graph-recovery outputs. The
dominant lesson of the early work is that high performance after oracle latent

                                             6
<PARSED TEXT FOR PAGE: 7 / 27>
alignment must not be conflated with deployable causal representation learn-
ing. Early learned-graph variants did not establish reliable graph recovery;
the supplied-graph KG formulation traded graph identification for additional
expert knowledge. A later small-scale anchor formulation obtained much
stronger support AUPRC than the historical KG publication table, but those
experiments differ in seeds, data sizes, and admitted test information. The
KG manuscript’s ten printed seed rows are arithmetically consistent, yet
its complete ten-seed per-method training traces and checkpoints were not
recovered. These gaps explain the emphasis of V3 on explicit split firewalls,
fixed model selection and stronger matched controls.

4. Problem formulation and scope
4.1. Latent causal process and heterogeneous interventions
    Consider a directed acyclic graph G∗ = (V, E ∗ ) with d = |V| mechanisms.
A synthetic latent state Z = (Z1 , . . . , Zd ) follows an additive structural model,
                      (          )
                                      (0)
             Zni = fi Zn,PaG∗ (i) + ϵni + Sni Rni ,       i = 1, . . . , d,      (1)

where n indexes samples, Sni ∈ {0, 1} indicates whether mechanism i actually
responded in sample n, and Rni is a signed, potentially variable effect. A
known regime target does not imply Sni = 1 for every sample. Evaluating a
method therefore requires both target-regime provenance and independently
held-out samplewise support labels in the synthetic setting.
   Each sample has two paired views X (1) , X (2) ∈ Rd and a binary observation
mask M ∈ {0, 1}2 . In the current simulator, the ith measurement channel
in each view is associated by construction with mechanism i; nonlinear
transforms, shared noise and nuisance terms modify the measured values.
At least one view is retained for each scored row. This restriction means
missingness results refer to the conditional population with one or more
available sources, not the unconditional missing-data process.

4.2. Knowledge and admissible information
    The inference system receives paired observations, source masks, regime
membership for control and anchor training data, and a supplied DAG G0 that
may be corrupted. The simulator also retains G∗ , Z, S and intervention effect
sizes, but these quantities must remain inaccessible to fitting, graph selection,
calibration and test-time scoring. They may be used only to generate worlds,

                                            7
<PARSED TEXT FOR PAGE: 8 / 27>
      Paired sensors         Control-fitted    Hidden-target      Dependence-aware           Weak-label fusion
   X (1) , X (2) ; mask M   graph residuals   anchor matching   joint residual evidence     mechanism scores Tni



                            Expert graph G0                       Held-out controls        Qualified global
                            candidate DAGs                         null calibration       control-null alarm


Figure 1: Schematic of the MICoRe-FUSE research workbench. The graph-alternative
branch and conformal module are separately evaluated components; the main initial
comparison evaluates dependence-aware binary any-intervention detection, while V3 targets
mechanism-level scores. This is an algorithm diagram, not evidence of successful real-world
validation.


to define the frozen synthetic protocol and to evaluate predictions after model
freezing. The implemented DAG candidates share a preregistered node order;
this is a stronger assumption than arbitrary unknown DAG learning.
    The data are divided into disjoint control-training, anchor-training, control-
validation, control-calibration, novel-regime support and query partitions.
Query observations are held out from fitting. The intended output is a
score Tni for every eligible sample–mechanism pair, along with a separate
sample-level alarm score such as Tnany = maxi Tni .

5. MICoRe-FUSE methodology
5.1. Graph-conditioned control residuals
    Given a candidate graph G, mechanism-specific conditional regressors are
fitted exclusively on control-training observations. For view v and mechanism
i, write                                 (             )
                               (v)   b(v) X (v)             (v)
                        (v)
                             X ni  − f i      n,PaG (i) − µi
                                                          b
                      rbni =                 (v)
                                                                .          (2)
                                           σbi
The present workbench uses ridge regressions with linear and squared parent
features and a variance floor; it is neither a universal neural encoder nor a
general latent recovery solution. The model obtains a two-component residual
                (1) (2)
vector rni = (rbni , rbni )⊤ . A shrinkage covariance estimated on controls models
cross-source dependence while stabilizing small-sample calculations.

5.2. Hidden-target anchor matching
    Each anchor regime is generated with a dominant, unknown mechanism.
For anchor a and mechanism i, an empirical residual-shift score is formed from


                                                        8
<PARSED TEXT FOR PAGE: 9 / 27>
magnitude changes across observed views. A one-to-one maximum-weight
assignment matches distinct anchor regimes to candidate mechanisms by the
Hungarian algorithm. This matching uses residual shifts, not the hidden
simulator target identifiers. Anchor-specific residual differences subsequently
determine empirical alternative-shift parameters. The design presupposes a
mechanism-diverse anchor panel; when these assumptions fail, an assignment
may be ambiguous or incorrect.

5.3. Dependence-aware residual evidence and missing sources
    For mechanism i, denote the indices of observed sources by On = {v :
Mnv = 1}. A Gaussian null and a symmetric shift alternative give a joint
residual likelihood ratio,
            1
            2
              φ(rni,On ; δi,On , Σi,On On + τ 2 I) + 21 φ(rni,On ; −δi,On , Σi,On On + τ 2 I)
Lni = log                                                                                       ,
                                          φ(rni,On ; 0, Σi,On On )
                                                                            (3)
where φ(·; µ, Σ) is a Gaussian density. The full covariance captures source
dependence. The independence control replaces the covariance with its
diagonal, and individual-view controls use one observed component only.
Equation (3) computes the observed Gaussian marginal, rather than imputing
an absent view with a fabricated zero measurement.
     The V3 fuse_anchor model additionally fits a regularized logistic interac-
tion head on signed and absolute residuals, squared terms, their product, the
joint evidence Lni and availability indicators. For each mechanism, the head
distinguishes control samples from samples in its assigned anchor environment.
Both the proposed head and the full-feature weak_logistic comparator use
the same type of weak regime supervision. Neither sees the true Sni during
fitting. Consequently, their output should be called an intervention score, not
a calibrated probability of individual compliance.

5.4. Fallible graph knowledge
    The graph-stress branch creates a finite family of DAGs around the
supplied expert graph by preregistered additions, deletions or mixed edits.
Each candidate is fitted on controls; its validation-control residual diagnostics
and an edit penalty produce normalized nonnegative weights qk . A possible
aggregate score is
                              K
                              ∑         (k)                  ∑
                     T ni =         qk Tni ,       qk ≥ 0,        qk = 1.                 (4)
                              k=1                             k


                                               9
<PARSED TEXT FOR PAGE: 10 / 27>
The weights are heuristic validation scores, not posterior probabilities of the
true graph. The preliminary wrong-prior diagnostic did not show a gain from
graph averaging. Expanded corrupted-graph experiments remain part of the
V3 plan.

5.5. Inductive support and control-null calibration
    At evaluation, only a disjoint, unlabeled support subset from a new regime
may modify explicitly allowed residual-shift parameters. The representation,
control regressors and graph selection must not ingest final query labels
or observations during fitting. For a fixed score, control-calibration values
       Ncal
{Lcal
   mi }m=1 yield upper-tail conformal ranks

                                    ∑Ncal    cal
                               1+     m=1 1{Lmi ≥ Lni }
                       pni =                              .                 (5)
                                       Ncal + 1
Under exchangeable calibration/test global controls, a Bonferroni-style alarm
mini pni ≤ α/d can limit the global-control familywise false-alarm probability
at α when the scoring rule and selection protocol are fixed appropriately.
It does not establish mechanism-specific null control conditional on other
intervened mechanisms, nor protection under control shift [9].

6. Implementation details and leakage-control design
   The frozen V3 implementation is a Python/scikit-learn research workbench,
not a pretrained foundation model or a deployed industrial sensor system.
The synthetic generator creates additive nonlinear structural causal worlds
and two separately corrupted, paired numerical measurements of each indexed
mechanism. Both views share the mechanism index by construction. Nonlinear
measurement distortions and correlated noise are introduced after sampling
the underlying causal world; source masks indicate missing observations.
Thus the current experiment studies residual fusion with known channel
semantics, rather than unsupervised discovery of causal factors from unaligned
photographs.
   Mechanism predictors are fitted on control-training samples. The anchor
matching step uses shifts in observed source residuals and an assignment
optimization, without direct access to simulated target identities. V3’s fusion
head is trained with weak
emphenvironment-level anchor membership information. For fairness, the


                                        10
<PARSED TEXT FOR PAGE: 11 / 27>
weak-logistic comparator may use the same supervision. Conditional model se-
lection must use only predefined training/validation splits. Final intervention-
response truth Sni is evaluation-only information; it is forbidden from regres-
sion fitting, anchor assignment, graph weighting, support-set adaptation and
calibration.
    For a new intervention regime, the learning code may adapt only prede-
clared parameters to an unlabeled support subset; query rows remain held out.
Individual sample IDs and reproducible source hashes are recorded, and all
methods operate on identical world and query splits. Explicit negatives tests
attempt to inject forbidden labels and duplicate IDs into training routines.
Nevertheless, passing canary tests is not the same as mathematically proving
the absence of leakage across every execution path. The execution bundle
contains only local V3 SMOKE evidence, not a verified complete PAPER
evaluation.
    The archived prototype used a synthetic missingness constraint ensuring
at least one observed sensor view per row; the achieved missingness pattern
therefore is conditional on at least one surviving source. It is not equivalent
to independent unconditioned source dropout at the nominal missing-rate
parameter, and it does not establish performance on fully unobserved mea-
surements. The requested MCAR, MAR and MNAR tests in N15 require
careful labeling of the mechanism actually implemented in each condition.

7. Evaluation protocol
7.1. Current preliminary prototype
    The first completed FUSE series comprised nine short, standalone CPU
notebooks for protocol guards, paired synthetic generation, multiview align-
ment, mixture residual inference, graph candidates, a frozen detector compar-
ison, missingness, conformal null stress and wrong-graph tests. Their saved
notebook executions contain no errors; successful execution is not evidence of
an empirically superior method. The principal detector benchmark included
three random seeds, three novel synthetic regimes and four competing scoring
rules, for 36 method–seed–regime summary rows. The mean fraction of posi-
tive samples was approximately 0.765, an important determinant of binary
average precision.
    The previous MICoRe-KG study used a different problem, simulator and
evaluation regime. In particular, its mechanism-level support AUPRC can-
not be compared directly with the new samplewise binary any-intervention

                                      11
<PARSED TEXT FOR PAGE: 12 / 27>
AUPRC. The earlier manuscript also reported per-seed and aggregate out-
comes without a recovered complete collection of paired baseline execution
logs. Accordingly, those figures are treated as archival, nonconfirmatory
context.

7.2. Frozen V3 confirmatory design
    The prepared V3 workbench changes the primary endpoint from sam-
plewise intervention presence to the pooled average precision over sample–
mechanism pairs. Its N11 primary study defines twelve reserved PAPER
seeds, with a control/anchor/validation/calibration/support/query split and
a common simulator configuration for all methods. Its default full configura-
tion has d = 8, 1,200 control-training samples, 400 samples per anchor, 400
validation controls, 600 calibration controls, 128 unlabeled support samples,
and 900 intervention-query and 900 control-query samples per seed. The 1:1
query cohort count is fixed; mechanism-level positive prevalence is measured
rather than assumed to be balanced.
    The primary matched methods are fuse_anchor, joint covariance scor-
ing, independent covariance scoring, two single-source controls, raw residual
surprise, a no-anchor variant, full-feature weak logistic regression and a no-
graph variant; the exact N11 list is fixed in the executable notebook. Fair
comparisons hold simulated worlds, allowed training labels, split IDs and
scoring endpoints fixed. N12 challenges the architecture with negative con-
trols; N13 varies dimensionality and sample size; N14–N18 test expert-graph
error, source dependence, MCAR/MAR/MNAR missingness, intervention
compliance and strength, control shift and induction from disjoint support.
N20 provides oracle-only diagnostics and N21 aggregates frozen raw outputs,
paired effect sizes and adjusted statistical tests. N19 is a strict real-data
provenance gate, not a completed physical experiment.
    Primary reporting will include pooled and node-macro support AUPRC,
intervention ranking accuracy (IRA), AUROC, baseline prevalence, runtime
and paired seed-level differences. Binary any-intervention AUPRC will be
explicitly secondary. Results from any future nonlinear-image representation
model must be reported under a distinct compatible protocol rather than
blended with the current indexed-sensor experiment.




                                     12
<PARSED TEXT FOR PAGE: 13 / 27>
Table 2: Preliminary FUSE results: binary any-intervention detection, not sample–
mechanism localization (three seeds × three novel regimes). Higher is better.
Method                                                                Mean binary AUPRC             Mean AUROC
Joint dependence-aware residual scoring                                          0.929044                        0.833711
Independent residual scoring                                                      0.928340                      0.836362
View 1 only                                                                       0.916672                       0.806204
View 2 only                                                                       0.914394                       0.796878


8. Results available at manuscript preparation
8.1. Preliminary binary intervention detection
    Table 2 reports the directly archived preliminary metrics. Joint scoring
gives the highest mean binary AUPRC among the four prototype meth-
ods, yet independent scoring gives slightly higher AUROC. The joint-minus-
independent AUPRC difference is only 0.000704 across the nine seed–regime
comparisons; the evidence does not establish a practically meaningful ad-
vantage from dependence modeling. In addition, the binary task is easier to
interpret as detection, not causal localization: a positive can be predicted
without the correct intervened mechanism being ranked first.

     Source 2                                           0.9144                                                  0.7969




     Source 1                                           0.9167                                                   0.8062




  Independent                                           0.9283                                                    0.8364




   Joint fusion                                         0.9290                                                    0.8337



              0.00   0.25           0.50         0.75    1.00             0.00   0.25        0.50        0.75              1.00
                            Binary intervention AUPRC                               Binary intervention AUROC




Figure 2: Preliminary sample-level binary detection across the same nine seed–regime
units. Bars show unweighted means of the archived CSV rows, separately for AUPRC
and AUROC; they do not measure correctness of the inferred causal mechanism. The
y-axis ranges are not truncated, and baseline intervention prevalence is approximately
0.765. Data source: 06_inductive_benchmark/per_seed_per_regime_metrics.csv.

   The seed–regime pairing makes the apparent aggregate improvement less
persuasive. Joint scoring exceeds independent scoring in only four of nine
pairs; its mean AUPRC gain of 0.000704 combines both gains and losses

                                                                 13
<PARSED TEXT FOR PAGE: 14 / 27>
(Fig. 3). At the seed level, the mean difference changes sign between runs: the
three mean differences are approximately +0.00454, −0.00132 and −0.00111
for seeds 11, 23 and 37. The three seeds are too few for robust generalization
or inferential claims, and the nested regimes should not be treated as nine
independent training replications.

  Seed 37 / regime 2

  Seed 37 / regime 1

  Seed 37 / regime 0

  Seed 23 / regime 2

  Seed 23 / regime 1

  Seed 23 / regime 0

  Seed 11 / regime 2

  Seed 11 / regime 1

  Seed 11 / regime 0                                                        Seed 11        Seed 23    Seed 37

                       −15   −10   −5        0            5            10             15         20       25
                                        Joint minus independent AUPRC (× 10⁻³)




Figure 3: Matched, descriptive differences in binary detection AUPRC for joint minus
independent scoring. Each marker is one seed–regime pair; positive means joint performed
better. Four of nine differences are positive, and the average is only 0.000704. Three seeds,
rather than the nine nested pairs, are the main independent replication units. Source:
archived Notebook 06 CSV.


8.2. Ancillary stress and ablation observations
    A one-seed anchor-only multiview representation check yielded evaluation-
only latent MCC of about 0.612. A separate single-seed, three-regime joint
residual diagnostic found mean binary AUPRC near 0.9315, against 0.9170
for the independent version; it is less robust than the nine-pair comparison
above. Under nominal control-null α = 0.10, the empirical false-alarm rate
across 25 experimental trials per null condition was 0.098 with exchangeable
controls and 0.304 under deliberately shifted controls. This is evidence of
failure under shift, not universal calibration. An initial wrong-graph ensemble
comparison yielded mean binary AUPRC 0.943990 with validation-weighted
averaging and 0.944513 for its wrong-prior-only comparator, providing no
graph-averaging improvement. The source-missingness/nuisance stress grid
contained 36 summary rows at one seed and cannot support confidence
intervals across independent worlds.
    Figure 4 shows the individual control-null trial rates instead of only their
aggregate means. Each condition comprised 25 trials with 180 calibration

                                                 14
<PARSED TEXT FOR PAGE: 15 / 27>
Table 3: Available preliminary diagnostics. Methods, seeds and endpoints differ across
rows and must not be ranked as one benchmark.
Diagnostic                  Observed value                Interpretation
One-seed latent align- MCC ≈ 0.6118                   Evaluation-only recovery
ment                                                  diagnostic; not identifiabil-
                                                      ity.
Joint vs independent        0.9315 vs 0.9170 binary Small preliminary compar-
(one seed)                  AUPRC                     ison, not a population esti-
                                                      mate.
Control-null false alarms   0.098 exchangeable; 0.304 Nominal α = 0.10; shift
                            shifted                   breaks empirical validity.
Wrong-graph averaging       0.943990       weighted; No evidence of benefit
                            0.944513 wrong-only       from weighting.
Missingness–nuisance        36 summary rows; one seed Stress executed; replica-
grid                                                  tion still required.


and 180 test-control observations per trial. Exchangeable controls had mean
false-alarm rate 0.098 (trial-to-trial standard deviation about 0.030); shifted
controls reached 0.304 (standard deviation about 0.042). The displayed
standard deviations describe the particular repeated simulation trials and
are not a claim of exchangeability or robustness across unrelated physical
environments.
    The missingness/nuisance grid (Fig. 5) is a complementary single-seed
stress check. It exposes conditions where dependence-aware scoring may help
or hurt, but no cell in this nine-condition panel estimates an across-world
effect or demonstrates reliable handling of missing-not-at-random signals.
The figure reports requested source-missingness proportions rather than an
implied independently sampled dropout probability for zero-view samples.

8.3. Historical development evidence, not FUSE replication
    The original single-seed learned-graph MICoRe quick run had representa-
tion MCC approximately 0.392 and graph F1 equal to zero; several redesigned
variants similarly failed reliable graph recovery. An oracle-informed residual
inference experiment achieved support AUPRC near 0.996, showing that
correct mechanism coordinates make the residual task substantially easier but
not that these coordinates can be obtained from unrestricted observations.
The later MICoRe-ARM five-seed representation-stage support AUPRC was

                                         15
<PARSED TEXT FOR PAGE: 16 / 27>
                                                                        Nominal 10%
                            40
     False-alarm rate (%)




                            30                                                                                                                                                                                        30.4%



                            20




                            10                                                                  9.8%



                             0
                                                                        Exchangeable controls                                           Shifted instrument controls




Figure 4: Control-null alarm rate under exchangeability and a deliberately shifted sen-
sor/instrument condition. Small points are the 25 archived Monte Carlo trial out-
comes in each condition; black diamonds are means and vertical bars show one trial-
level sample standard deviation. The dashed line is the nominal 10% rate. The ob-
served shift failure is evidence against claiming distribution-free robustness. Source:
08_conformal/null_alarm_montecarlo.csv.




                                                                                                                                                                      Joint − independent AUPRC (percentage points)
                                 Shared nuisance standard deviation




                                                                                                                                                            2.0
                                                                       0.0            +0.72                  +0.02                  +1.14
                                                                                                                                                            1.5

                                                                                                                                                            1.0

                                                                                                                                                            0.5

                                                                      0.45            +1.02                  +1.56                  -1.52                   0.0

                                                                                                                                                            −0.5

                                                                                                                                                            −1.0

                                                                                                                                                            −1.5
                                                                       1.0            +0.26                   -1.26                 +2.04
                                                                                                                                                            −2.0


                                                                                        0%                    25%                   55%
                                                                                                Requested source missingness rate



Figure 5: Exploratory one-seed source-missingness and shared-nuisance stress: joint minus
independent binary AUPRC, in percentage points. Each cell is a different synthetic setting
from seed 41; this is not a confidence-interval or multi-seed robustness result. Source:
07_stress/stress_metrics.csv.



                                                                                                                 16
<PARSED TEXT FOR PAGE: 17 / 27>
0.7019 ± 0.2036, with learned-graph F1 remaining zero. These observations
led to the graph-supplied MICoRe-KG model.
    The MICoRe-KG manuscript reported, over ten synthetic seeds, support
AUPRC 0.559 ± 0.210, latent MCC 0.811 ± 0.074, IRA 0.602 ± 0.213 and
ECE 0.259 ± 0.112. Its supplementary seed rows are arithmetically con-
sistent with these aggregates. Nevertheless, original complete per-method
raw predictions/checkpoints were not recovered, and the existing executed
publication notebook was a one-seed smoke run. The former experiment also
aligned learned coordinates with ground-truth latents before a downstream
residual evaluation and permitted non-anchor observations to contribute to
representation training. We therefore exclude all historical aggregate numbers
from the V3 confirmatory evidence table.
    The historical KG publication comparison, as transcribed from its
manuscript, appears in Table 4. The resulting bars (Fig. 6) show substantial
reported seed variance; they are preserved to document the older paper’s
argument, not to establish a current FUSE baseline or to independently
validate its claimed significance.

Table 4: Historical MICoRe-KG manuscript-reported aggregate results, ten seeds. The full
baseline paired seed logs/checkpoints were not recovered. Mechanism support AUPRC is a
different endpoint and protocol from the FUSE binary AUPRC.
          Method              Latent MCC       Support AUPRC             IRA
          MICoRe-KG           0.811 ± 0.074      0.559 ± 0.210   0.602 ± 0.213
          ControlAE           0.714 ± 0.092      0.380 ± 0.096   0.363 ± 0.125
          VAE                 0.558 ± 0.070      0.405 ± 0.106   0.451 ± 0.126
          iVAE                0.460 ± 0.055      0.191 ± 0.006   0.249 ± 0.061
          Residual surprise   0.714 ± 0.092      0.375 ± 0.096   0.410 ± 0.123
          Oracle-Z+CIR        1.000 ± 0.000      0.990 ± 0.004   0.994 ± 0.002


   The ten MICoRe-KG supplementary seed values vary substantially (Fig. 7);
their rounded mean is 0.5586 with sample standard deviation 0.2098. The
underlying manuscript table is an archival source, not a recovered full ex-
periment log, and the earlier latent-alignment and transductive constraints
preclude treating its scores as an inductive comparator against FUSE.

8.4. Historical KG sensitivity analyses and caveats
    The historical KG supplement reported additional exploratory analy-
ses. The recorded support-size sequence k = 8, 16, 32, 64, 128 produced

                                          17
<PARSED TEXT FOR PAGE: 18 / 27>
                                             1.0
                                                                                                     Manuscript-reported, unverified raw execution
    Reported support AUPRC (mean ± SD)




                                             0.8



                                             0.6



                                             0.4



                                             0.2



                                             0.0
                                                        KG         ControlAE              VAE                  iVAE              Residual
                                                                                                                                 surprise



Figure 6: Historical manuscript-reported KG support AUPRC with reported across-seed
standard deviations. The oracle is omitted to allow comparison among deployable-labelled
manuscript methods; the chart does not constitute independent regeneration or confirmation
of paired baseline testing. Source: transcribed KG publication Table 1.




                                             1.0
                                                                                                         Mean 0.559          Mean ± 1 sample SD
          Reported mechanism support AUPRC




                                             0.8



                                             0.6



                                             0.4



                                             0.2



                                             0.0
                                                   11    23   37         41         53          67        79          83         97         101
                                                                               Reported MICoRe-KG seed




Figure 7: Historical MICoRe-KG mechanism-localization support AUPRC from the ten
printed supplementary rows in the earlier manuscript. Dashed line: arithmetic mean;
light band: one sample standard deviation. These are manuscript-reported values, not
regenerated full experimental traces, and this figure deliberately is not presented as a direct
FUSE comparison.




                                                                                     18
<PARSED TEXT FOR PAGE: 19 / 27>
AUPRC values 0.575, 0.584, 0.596, 0.592, 0.587, respectively. This nearly flat
pattern was not shown to arise from a leak-free adaptation to a new inter-
vention regime. The reported sample-size diagnostic was also nonmonotonic:
0.911, 0.912, 0.710, 0.559 at 200, 500, 1000, 1600 samples per environment. The
latter result demands investigation of optimization or evaluation changes; it
is not evidence of a conventional learning curve.
    The old four-node graph perturbation diagnostic reported support AUPRC
0.559, 0.628, and 0.688 for zero, one and two actual disagreements. Because
a four-node ordered DAG has only six eligible edges, nominal percentage
increments collapsed to the same discrete graph edits, and better performance
at more corruption is not proof of graph robustness. Heavy-tail adaptation
reported AUPRC 0.666 for Gaussian CIR and 0.681 for an adaptive Student-t
variant, with an exploratory nonsignificant paired difference; its Brier score
deteriorated from 0.205 to 0.283. An oracle-aligned counterfactual analysis
reported reduced latent and observation-space RMSE, but its use of true
latent alignment before residual inference prevents a deployable counterfactual
claim. These diagnostic outcomes are listed in the companion supplement,
with their manuscript-reported provenance clearly stated.

8.5. Confirmatory outcomes not yet observed
    No numerical outcomes from the full V3 PAPER configurations have been
incorporated in this draft. Table 5 distinguishes local code smoke-tests from
the missing full experiment evidence.




                                      19
<PARSED TEXT FOR PAGE: 20 / 27>
Table 5: Evidence required before replacing this working draft with a confirmatory paper.
“Full run absent” indicates that no verified full PAPER-mode numerical outcome has been
incorporated.
Batch          Required scientific claim test                          Status
N10            Frozen sample IDs, oracle- and label-leakage guards     Smoke-tested
N11            Twelve reserved PAPER seeds (from a 20-seed pre-        Full run absent
               set pool), paired mechanism-AUPRC comparison
N12–N13        Strong negative controls and dimension/scale repli-     Full run absent
               cation
N14–N18        Graph errors, correlated/missing sensors, compli-       Full run absent
               ance, calibration, support-size stress
N19            Real, independently measured paired physical            Data missing
               streams and documented actuator semantics
N20            Labeled oracle upper bound, isolated from deploy-       Full run absent
               able inference
N21            Paired intervals/tests, source hashes, manuscript       Full run absent
               result freeze


9. External datasets and physically grounded benchmark design
    A serious multisource information-fusion claim needs independently mea-
sured input streams, with a documented sample/time pairing key and ground-
truth semantics appropriate for the chosen endpoint. Two benchmark families
provide complementary opportunities. The Causal Chambers light tunnel has
controlled actuator interventions, numerical sensors and camera observations,
and published causal models [7]. The PRONTO heterogeneous process bench-
mark combines process measurements, ultrasonic/pressure streams, alarms
and video across induced-fault conditions [15]. They should not be treated as
interchangeable supervised localization datasets.
    For Causal Chambers, the first task should be intervention-condition or
actuator-target ranking using genuine paired measurements, not an unsup-
ported claim of sample-specific compliance. If a dataset cannot establish an
independent response label for each sensor mechanism, the endpoint must be
renamed accordingly. PRONTO can test whether covariance-aware residual
fusion improves fault detection and diagnosis with genuine heterogeneous
views, but its induced-fault labels may not identify a unique instantaneous
causal mechanism. Across both sources, use run-level rather than random-row
splits, record allowed input variables, and compare sensor-only, early/late

                                           20
<PARSED TEXT FOR PAGE: 21 / 27>
Table 6: Candidate physical evaluations. No MICoRe-FUSE numerical result on either
dataset is currently recovered. Task labels must be audited rather than inferred from
filenames.
Source                 Measurements / interven- Required label and split audit
                       tions
Causal Chambers        Camera, photodiode and        Verify experiment-level image–sensor
light tunnel           system readings; controlled   pairing, hold out complete runs, ex-
                       actuator settings             clude actuator setting channels from
                                                     prediction, distinguish assigned tar-
                                                     gets from sample-level response.
PRONTO        multi-   Process values,      ultra-   Align modalities by true time/run
phase flow             sonic/pressure, alarm logs    identifiers, use fault episodes as docu-
                       and video under induced       mented, compare source-specific and
                       faults                        multimodal fault localization; do
                                                     not invent sample-by-mechanism re-
                                                     sponse truth.


fusion, matched supervised baselines and a graph-free model. External CRL
baselines such as CITRIS are meaningful only under matching input and
supervision requirements [6, 8].

10. Discussion
    The preliminary result is narrower than the original project aspiration.
Multiple observations can be fused within a graph-residual model, but a higher
detection score relative to a single view does not prove that dependence-aware
fusion is necessary. The leading comparison—joint against independent
scoring—differs by less than one thousandth of average precision, and the
alternative performs marginally better in AUROC. This requires an explicit
evaluation against full-feature weak logistic regression and graph-free controls
on the mechanism-level endpoint. The planned confirmatory experiment is
designed to permit a negative conclusion if the advantage does not survive
matched supervision.
    The experiment also distinguishes three kinds of uncertainty. First, mea-
surement uncertainty arises from source dependence and missing channels.
Second, structural uncertainty arises from an imperfect expert DAG and
cannot be removed by graph-weight normalization alone. Third, decision
uncertainty arises when a high residual score triggers an alarm. The observed
false-alarm increase under control shift demonstrates that a fixed conformal

                                           21
<PARSED TEXT FOR PAGE: 22 / 27>
threshold cannot be presumed reliable for every operating regime. A defensi-
ble system must report that limitation rather than extending a control-null
statement to arbitrary interventions.
    For the current model, a practical advantage is transparency. The sim-
ulator exposes exact mechanism support for evaluation, the regressors use
graph-defined parents, anchor matching is auditable, and each method emits
per-sample scores. However, the aligned mechanism channels are a strong
form of supplied semantic knowledge. This prevents the experiment from
answering the larger problem of discovering latent causal variables from un-
constrained camera or text inputs. Future work on learned representation
alignment should be evaluated as a separate extension, not silently assumed
within the current results.

11. Limitations and threats to validity
Synthetic-only evidence.. All numerical FUSE results presented here derive
from synthetic paired sources, not physically independent sensor systems.
Their shifts, masks and nuisance processes are under simulator control. A
second synthetic rendering must never be described as a distinct real mea-
surement modality.

Nonidentifiability and channel indexing.. Mechanism-channel correspondence
is built into the data. The current model does not inherit general nonlinear
identifiability guarantees from prior CRL methods [2, 5].

Weak supervision and baseline fairness.. Anchor regime membership is avail-
able to the learned fusion head; it must likewise be available to the logistic
baseline. Performance gains may arise from that supervision rather than
cross-source dependence.

Incomplete replication.. Three seeds in the primary prototype, single-seed
graph/missingness stress and absent full V3 PAPER results are inadequate
for a stable claim. The prior MICoRe-KG aggregates are not reproducible
from recovered complete per-method execution records.

Selection, calibration and shift.. The graph prior, training masks and cali-
brated score must remain frozen independently of final query labels. Conformal
validity is global-control-specific and exchangeability-qualified; the observed
shifted-control failure is material.

                                      22
<PARSED TEXT FOR PAGE: 23 / 27>
Physical labels.. A chamber’s commanded intervention target need not equal
a binary per-sample response. Any real-data ground-truth claim requires a
documented operational definition and measurement source.

12. Research completion plan
    The first priority is to execute N11 over its twelve preregistered reserved
PAPER seeds (a fixed subset of the twenty-seed pool) and preserve every
method’s per-sample mechanism scores, query labels, split IDs, fit configu-
ration and source hash. The study must report independent-world seedwise
differences of fuse_anchor against weak_logistic and independent source
scoring, with uncertainty intervals rather than significance claims from pooled
rows alone. A positive mean gain with large uncertainty or strong failures in
some worlds should be reported as inconclusive.
    Next, N12–N18 must quantify the contributions of the graph, anchors,
cross-source interaction terms, missing-view marginalization, covariance mod-
eling, support-set adaptation and calibration. Planned stress conditions
include d = 4, 8, 12, 16; different training volumes; addition, deletion and
mixed graph errors; MCAR, MAR and MNAR; varying source correlations;
one-, two- and four-target regimes; and low compliance or effect strength. All
numerical claims should be tied to independently seeded experimental worlds
and preregistered reporting rules.
    Finally, physical evaluation requires two genuinely measured, appropriately
paired modalities and a verified sample/run manifest. Causal Chambers is
a candidate source, not a completed benchmark [7]. Any noncompatible
CRL comparison must state its additional inputs, target annotations and
computational budget. N21 is designed to block final evidence claims when
requisite archives are absent. Only after this process should the title, abstract
and conclusion be updated to assert a demonstrated localization benefit, if
one exists.

13. Reproducibility and figure provenance
   Figures 2 and 3 are regenerated directly from the saved Notebook 06
summary CSV; Figs. 4 and 5 use the executed Notebook 08 and 07 CSVs,
respectively. No model retraining was performed solely for these figures.
Figure 7 uses only the earlier MICoRe-KG manuscript’s ten printed seed
values, with no claim of recovered training runs. This draft ships the input

                                       23
<PARSED TEXT FOR PAGE: 24 / 27>
CSVs, plotting source, and vector PDF plots so their arithmetic can be
checked independently. The new V3 notebook archive contains source and
local SMOKE-test evidence, not full PAPER-mode results. A separate copy of
the notebooks was preconfigured to launch in PAPER mode; a configuration
edit is not an observed experiment; no V3 efficacy point estimates appear
in the results section. Changes to confirmatory methods after unblinding a
reserved PAPER set would require a fresh untouched seed set for independent
confirmation.

14. Conclusion
    MICoRe-FUSE investigates whether causally structured residuals from
paired, imperfect measurement sources can localize heterogeneous interven-
tions more reliably than independent and single-source models. The available
prototypes demonstrate implementability and preliminary sample-level inter-
vention detection, not verified causal mechanism localization. The principal
archived comparison yields binary AUPRC 0.9290 for joint scoring and 0.9283
for independent scoring; such a small difference is insufficient evidence of a
fusion-specific advance. Calibration checks additionally reveal a substantial
false-alarm increase under shifted controls. A frozen mechanism-level evalua-
tion, strong supervision-matched baselines, and authentic physical paired data
are necessary before drawing a positive journal-level conclusion. Reporting
these boundaries is part of the method’s evaluation rather than an obstacle
to be omitted.

Declarations
Funding. To be completed by the authors before submission.
Competing interests. To be confirmed by the authors before submission.
Data and code availability. Preliminary source notebooks and archived
CSV-level prototype results have been preserved in the research project. The
current public repository may describe an older model; an anonymous, version-
locked release of the FUSE implementation, processed data manifests and full
PAPER-mode results is required before submission. No physical benchmark
results are claimed.
Ethics. The results reported in this draft use synthetic experimental data;
any future physical or human-derived dataset requires dataset-specific ethics
and license review.

                                     24
<PARSED TEXT FOR PAGE: 25 / 27>
Author contributions. Withheld pending the finalized author list and
contribution confirmation.

References
 [1] I. Khemakhem, D. Kingma, R. Monti, A. Hyvärinen, Variational autoen-
     coders and nonlinear ICA: A unifying framework, in: Proceedings of
     AISTATS, PMLR 108, 2020, pp. 2207–2217. https://proceedings.ml
     r.press/v108/khemakhem20a.html.
 [2] D. Yao, D. Xu, S. Lachapelle, S. Magliacane, P. Taslakian, G. Martius,
     J. von Kügelgen, F. Locatello, Multi-view causal representation learning
     with partial observability, in: International Conference on Learning
     Representations, 2024. https://proceedings.iclr.cc/paper_files/
     paper/2024/hash/956e5427549a82a7472e02adc88360e9-Abstract-C
     onference.html.
 [3] B. Varıcı, E. Acartürk, K. Shanmugam, A. Tajer, General identifiability
     and achievability for causal representation learning, in: Proceedings of
     AISTATS, PMLR 238, 2024, pp. 2314–2322. https://proceedings.ml
     r.press/v238/varici24a.html.
 [4] B. Varıcı, E. Acartürk, K. Shanmugam, A. Tajer, Linear causal rep-
     resentation learning from unknown multi-node interventions, in: Ad-
     vances in Neural Information Processing Systems 37, 2024. https:
     //proceedings.neurips.cc/paper_files/paper/2024/hash/ca7
     0528fb11dc8086c6a623da9f3fee6-Abstract-Conference.html.
 [5] B. Varıcı, E. Acartürk, K. Shanmugam, A. Kumar, A. Tajer, Score-
     based causal representation learning: Linear and general transformations,
     Journal of Machine Learning Research 26 (112) (2025) 1–90. https:
     //www.jmlr.org/beta/papers/v26/24-0194.html.
 [6] P. Lippe, S. Magliacane, S. Löwe, Y.M. Asano, T. Cohen, S. Gavves,
     CITRIS: Causal identifiability from temporal intervened sequences, in:
     Proceedings of ICML, PMLR 162, 2022, pp. 13557–13603. https://pr
     oceedings.mlr.press/v162/lippe22a.html.
 [7] J.L. Gamella, J. Peters, P. Bühlmann, Causal chambers as a real-world
     physical testbed for AI methodology, Nature Machine Intelligence 7
     (2025) 107–118. https://doi.org/10.1038/s42256-024-00964-x.

                                     25
<PARSED TEXT FOR PAGE: 26 / 27>
 [8] J.L. Gamella, S. Bing, J. Runge, Sanity checking causal representation
     learning on a simple real-world system, in: Proceedings of ICML, PMLR
     267, 2025, pp. 18143–18169. https://proceedings.mlr.press/v267/g
     amella25a.html.

 [9] A.N. Angelopoulos, S. Bates, Conformal prediction: A gentle introduc-
     tion, Foundations and Trends in Machine Learning 16 (2023) 494–591.
     https://doi.org/10.1561/2200000101.

[10] X. Han, S. Absar, L. Zhang, S. Yuan, Root cause analysis of anoma-
     lies in multivariate time series through Granger causal discovery, in:
     International Conference on Learning Representations, 2025. https:
     //proceedings.iclr.cc/paper_files/paper/2025/hash/6fde9647
     9648d71e4fd9724374bf76eb-Abstract-Conference.html.

[11] J. Brehmer, P. de Haan, P. Lippe, T. Cohen, Weakly supervised causal
     representation learning, in: Advances in Neural Information Processing
     Systems 35, 2022. https://proceedings.neurips.cc/paper_files/p
     aper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-C
     onference.html.

[12] J. Kuipers, G. Moffa, The interventional Bayesian Gaussian equivalent
     score for Bayesian causal inference with unknown soft interventions, in:
     Proceedings of Causal Learning and Reasoning, PMLR 275, 2025, pp.
     772–791. https://proceedings.mlr.press/v275/kuipers25a.html.

[13] T. Chen, K. Bello, F. Locatello, B. Aragam, P. Ravikumar, Identifying
     general mechanism shifts in linear causal representations, in: Advances
     in Neural Information Processing Systems 37, 2024. https://proceedi
     ngs.neurips.cc/paper_files/paper/2024/hash/4ae163cb8788970
     e53b4fd9578141139-Abstract-Conference.html.

[14] O. Hennhöfer, M. Kirsch, C. Preisach, Conformal anomaly detection
     in Python: Moving beyond heuristic thresholds with nonconform, in:
     Proceedings of COPA, PMLR 329, 2026, pp. 613–632. https://procee
     dings.mlr.press/v329/hennhofer26a.html.

[15] A. Stief, R. Tan, Y. Cao, J.R. Ottewill, N.F. Thornhill, J. Baranowski,
     A heterogeneous benchmark dataset for data analytics: Multiphase


                                     26
<PARSED TEXT FOR PAGE: 27 / 27>
    flow facility case study, Journal of Process Control 79 (2019) 41–55.
    https://doi.org/10.1016/j.jprocont.2019.04.009.

[16] C.K. Assaad, I. Ez-Zejjari, L. Zan, Root cause identification for collective
     anomalies in time series given an acyclic summary causal graph with
     loops, in: Proceedings of AISTATS, PMLR 206, 2023, pp. 8395–8404.
     https://proceedings.mlr.press/v206/assaad23a.html.

[17] X. Zheng, B. Aragam, P.K. Ravikumar, E.P. Xing, DAGs with NO
     TEARS: Continuous optimization for structure learning, in: Advances
     in Neural Information Processing Systems 31, 2018. https://proceedi
     ngs.neurips.cc/paper_files/paper/2018/hash/e347c51419ffb23
     ca3fd5050202f9c3d-Abstract.html.

[18] X. Zhang, C. Song, W. Dai, H. Ali, J. Zhao, F. Gao, Knowledge-informed
     causal graph deviation network for industrial anomaly detection and root
     cause localization, IEEE Transactions on Cybernetics (2026), advance
     online publication. https://doi.org/10.1109/TCYB.2026.3743276.

[19] Y. Yu, H.R. Karimi, P. Kundu, E. Zio, K. Feng, A multi-channel data
     fusion-enabled multilevel graph-guided framework for fault diagnosis in
     rotating machinery under extreme biased data, Information Fusion 134
     (2026) 104339. https://doi.org/10.1016/j.inffus.2026.104339.

[20] Y. Yu, H.R. Karimi, L. Gelman, J. Tian, P. Mei, A novel multi-source sen-
     sor correlation adaptive fusion framework with uncertainty quantification
     for intelligent fault diagnosis, Reliability Engineering & System Safety
     267 (2026) 111812. https://doi.org/10.1016/j.ress.2025.111812.

[21] P. You, L. Wang, A. Nguyen, X. Zhang, B. Huang, Channel-adaptive
     generative reconstruction and fusion for multi-sensor graph features in
     few-shot fault diagnosis, Information Fusion 127 (2026) 103742. https:
     //doi.org/10.1016/j.inffus.2025.103742.




                                       27

