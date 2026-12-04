# Text extraction: MICoRe_FUSE_V3_Reviewed_Revised_Elsevier_Manuscript.pdf

Source ID: libfile_f942bfc88d208191a526d7f4495dc21c. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 36>
  MICoRe-FUSE: Auditing Graph-Guided Multisource
  Residual Fusion for Causal Intervention Localization
                            Anonymous Authors
              Affiliations withheld for anonymous manuscript review




Abstract
Detecting an intervention in a multi-sensor system does not identify which un-
derlying mechanism was directly perturbed, especially when downstream mea-
surements respond indirectly. We audit MICoRe-FUSE, an observation-space,
graph-guided residual workbench with two paired mechanism-indexed syn-
thetic views, weakly supervised anchor-to-mechanism assignment, a covariance-
aware Gaussian mixture likelihood, and a learned residual-feature fusion head.
Unlike general causal representation learning, the present implementation as-
sumes known mechanism-to-channel correspondence and an ordered candidate
DAG. Historical oracle and transductive MICoRe-KG results are reported
separately from prospective FUSE evidence. The original three-world FUSE
prototype achieved 0.9290 binary any-intervention AUPRC, a 0.0007 dif-
ference over independent scoring. We subsequently executed the frozen
V3 configuration on twelve independent synthetic worlds, obtaining pooled
sample-by-mechanism AUPRC 0.6240 ± 0.0231 for the learned fusion head
and 0.6188 ± 0.0327 for a weakly supervised logistic comparator (paired mean
difference +0.0052, 95% world-bootstrap interval [−0.0049, 0.0157]). Gaussian
joint and independent residual scores yielded 0.5070 and 0.5050 AUPRC. Post-
review matched-supervision ablations on twenty worlds showed essentially
unchanged AUPRC when the Gaussian likelihood feature was replaced by an
independent likelihood or removed, indicating that the current learned head’s
advantage does not establish a contribution from covariance-aware pooling. A
targeted upstream-intervention diagnostic exposed enhanced downstream false
alarms under graph-edge deletion. Other completed PAPER-mode modules
tested negative controls, graph error, source missingness, intervention com-
pliance, support adaptation and control-null shift. No compatible authentic
physical paired-mechanism benchmark has yet been executed. Consequently,
<PARSED TEXT FOR PAGE: 2 / 36>
we report a reproducible synthetic mechanism-localization audit, not demon-
strated superiority of causal sensor fusion or a submission-ready physical
intervention-localization method.
Keywords: causal intervention localization, multisource information fusion,
causal mechanism residuals, uncertain expert graphs, incomplete sensor
measurements, conformal calibration

Manuscript status (6 November 2026): Anonymous updated research
working draft; the original 12-world N11 primary protocol and several PAPER-
mode stress suites have now been run. Full real-data validation, external SCM
attribution baselines, and defensible fusion-specific gains remain outstanding.

1. Introduction
    Paired industrial sensors can yield an anomaly without revealing its initi-
ating cause. High-dimensional systems rarely present a single unambiguous
signal of an intervention. An industrial process may be observed through
several sensors, a biological mechanism through correlated measurements,
and a simulated causal environment through multiple nonlinear renderings.
When a distribution changes, a useful diagnostic system should distinguish
the occurrence of a change from its causal location. A high anomaly-detection
score can be compatible with either a correctly localized cause or a down-
stream response to an intervention elsewhere in the system. In the latter case,
operational decisions based only on aggregate anomaly scores may target the
wrong component.
    The current model addresses mechanism-indexed residual diagnosis, not
blind nonlinear latent recovery. Causal representation learning (CRL) seeks
variables that correspond to latent generative factors rather than arbitrary
predictive features. Identification results for nonlinear or intervention-based
settings require carefully stated assumptions about auxiliary variables, trans-
formation families, intervention targets and available views [1, 2, 3, 4]. Trans-
lating such results into robust intervention diagnosis remains difficult. Recent
evaluation on a controlled physical system showed that several CRL methods
failed even when experimental conditions were designed to be favorable [5].
Thus, nominal latent alignment or reconstruction quality alone should not be
treated as direct evidence of localization reliability.
    A further difficulty is heterogeneous response. A regime may specify an
actuator or intervention target, but each sample may respond with a different

                                       2
<PARSED TEXT FOR PAGE: 3 / 36>
probability, direction or magnitude. An intervention label at the environment
level is therefore not the same as a sample-level mechanism-response label.
Similarly, the availability of an expert causal graph need not imply that all
supplied edges are correct. Even with a correct graph, the residual evidence
from two sensors may be redundant, correlated, missing, or shifted by common
nuisance factors. A simple product of independent source likelihoods can
double-count shared noise.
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
    The present study audits the full research history and now reports a
12-world mechanism-localization benchmark, along with new post-review com-
parisons that isolate weak supervision from covariance modeling. The evidence
supports functioning mechanism-indexed residual inference in a synthetic
setting, not a demonstrated incremental contribution from dependence-aware
likelihood pooling. The results also reveal failure under missing graph edges
and shifted control measurements; strong external baselines and authentic
physical validation are still necessary.

2. Related work
2.1. Representation identifiability and interventional structure
    An important precursor to interpretable latent models is the identifiable
nonlinear independent-component/variational framework of Khemakhem et
al. [1], which clarifies the role of observed auxiliary variables. Multiview
CRL with partial observability has established identification guarantees under
explicit relationships between the views and underlying latent factors [2].
Intervention-based CRL has developed guarantees for unknown or uncoupled
intervention targets and for score-based recovery under linear and general
transformations [3, 6, 4]. These results do not transfer automatically to

                                      3
<PARSED TEXT FOR PAGE: 4 / 36>
the weaker observation setting studied here. Our current implementation
assumes that each sensor already exposes channels associated with causal
mechanism indices. It does not discover arbitrary aligned causal factors from
unstructured images.
   CITRIS uses image sequences and intervention information to learn tem-
porally grounded causal factors [7]. Because its input and supervision as-
sumptions differ from our paired, channel-indexed sensor simulator, numerical
comparisons to CITRIS without a protocol-matched implementation would
be misleading. We therefore regard official CRL implementations as future
conditional baselines rather than completed comparisons.

2.2. Residual attribution and mechanism-shift diagnosis
     Root-cause analysis in multivariate time series has been addressed by
methods that treat anomalies as perturbations of exogenous causal mech-
anisms. AERCA combines Granger causal discovery with exogenous-noise
deviation scores [8]; a strong comparison must therefore go beyond claiming
that residual-based localization is new. More generally, mechanism-shift iden-
tification and weakly supervised causal modeling have established substantive
results under their own assumptions [9, 10]. Causal root-cause attribution
from a supplied structural graph has close precedents in distribution-change
decomposition and sample-level outlier attribution [11, 12, 13, 14]. Therefore
neither causal residual scoring nor the sample-by-mechanism output alone
constitutes novelty. The testable incremental question is whether correlated
and intermittently missing paired observed sources, with weakly matched
intervention anchors, offer a meaningful gain over a supervision- and feature-
matched causal residual model. The new V3 results do not yet establish such
a gain.

2.3. Graph uncertainty and multisource information fusion
    A supplied expert graph can be informative without being correct.
Bayesian methods for unknown soft interventions have treated structural
uncertainty explicitly [15]. The current FUSE graph candidates instead
receive heuristic validation weights; the resulting scores are not Bayesian
posterior probabilities. Likewise, dependence-aware sensor pooling, Gaussian
observed-marginal likelihoods and classical generalized likelihood-ratio
process monitoring are established modeling tools [16]. The scientific question
is whether these tools, in a causal-mechanism-indexed residual system, add
reproducible localization value beyond source concatenation, supervised

                                      4
<PARSED TEXT FOR PAGE: 5 / 36>
learning on the same anchors and independently scored views. This requires
careful matched controls and does not follow from attractive architectural
diagrams.

2.4. Recent knowledge-guided diagnosis and sensor-fusion competitors
    Industrial causal diagnosis already combines prior process knowledge with
learned graph structure, normal-state predictors and root-cause ranking. The
2026 knowledge-informed causal graph deviation network (KCGDN) learns
constrained invariant structure and diagnoses deviations in industrial data [17];
EasyRCA also performs root-cause analysis using a supplied normal-regime
causal graph and changes in direct effects [18]. These methods make a broad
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
with measured variables and documented experimental conditions [22]. The
later optical-system sanity check found substantial gaps between CRL theory
and practical recovery [5]. These works justify a genuine physical benchmark,
but publicly available images and sensor measurements do not by themselves
guarantee samplewise synchronization, interchangeable mechanism semantics
or labels indicating whether an individual sample complied. Such prerequisites
must be verified before the current simulator-trained model can be evaluated
or described as real multisensor fusion.

                                       5
<PARSED TEXT FOR PAGE: 6 / 36>
2.6. Conformal uncertainty and distribution shift
    Split-conformal rank calibration provides finite-sample coverage or testing
statements when its exchangeability requirements and score-fitting restrictions
hold [23]. Here, conformal ranks are used only for a global control-null
alarm from fixed mechanism scores. We do not assert calibrated response
probabilities, mechanism-conditional error guarantees during interventions,
or distribution-free protection under shifted instruments. Conformal anomaly
detection remains a substantial existing literature [24].

3. Complete research trajectory and lessons
    The present FUSE design follows a sequence of documented failures and
partial successes; Table 1 preserves their scientific status. Values are drawn
from different simulation settings and cannot be interpreted as successive
improvements on one benchmark. In particular, an oracle experiment may
show what is possible with true mechanism coordinates while saying little
about identification from raw observations. Small-scale KBS tests and the
later KG manuscript were not comparable in size or evaluation regime.
    The original NOTEARS-style learned-graph direction [25] was later re-
stricted to a supplied graph after unstable quick graph-recovery outputs. The
dominant lesson of the early work is that high performance after oracle latent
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

                                            6
<PARSED TEXT FOR PAGE: 7 / 36>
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
FUSE V3     Twelve-world N11 and                 Mechanism scores obtained; fusion-specific
            other PAPER suites now               advantage unresolved.
            re-executed




                                             7
<PARSED TEXT FOR PAGE: 8 / 36>
where n indexes samples, Sni ∈ {0, 1} indicates whether mechanism i actually
responded in sample n, and Rni is a signed, potentially variable effect. A
known regime target does not imply Sni = 1 for every sample. Evaluating a
method therefore requires both target-regime provenance and independently
held-out samplewise support labels in the synthetic setting.
   Each sample has two paired views X (1) , X (2) ∈ Rd and a binary obser-
vation mask Mn ∈ {(1, 0), (0, 1), (1, 1)}. In the current simulator, the ith
measurement channel in each view is associated by construction with mech-
anism i; nonlinear transforms, shared noise and nuisance terms modify the
measured values. At least one view is retained for each scored row. The
simulator’s observation equation is
              (v)                                                 (v)
            Xni = svi avi Zni + 0.10 tanh(1.2Zni ) + λvi Un(v) + ξni ,        (2)

where svi ∈ {−1, 1}, avi > 0, Un(v) is a view-specific nuisance common across
                 (v)
channels, and ξni combines a shared across-view Gaussian disturbance with
an independent sensor disturbance. A negative requested source correlation
flips the sign of the shared term in the second view. These data-generation
coefficients are simulator provenance, never observed calibration features.
This restriction means missingness results refer to the conditional population
with one or more available sources, not the unconditional missing-data process.

4.2. Knowledge and admissible information
    The inference system receives paired observations, source masks, regime
membership for control and anchor training data, and a supplied DAG G0 that
may be corrupted. The simulator also retains G∗ , Z, S and intervention effect
sizes, but these quantities must remain inaccessible to fitting, graph selection,
calibration and test-time scoring. They may be used only to generate worlds,
to define the frozen synthetic protocol and to evaluate predictions after model
freezing. The implemented DAG candidates share a preregistered node order;
this is a stronger assumption than arbitrary unknown DAG learning.
    The data are divided into disjoint control-training, anchor-training, control-
validation, control-calibration, novel-regime support and query partitions.
Query observations are held out from fitting. The intended output is a
score Tni for every eligible sample–mechanism pair, along with a separate
sample-level alarm score such as Tnany = maxi Tni .




                                        8
<PARSED TEXT FOR PAGE: 9 / 36>
      Paired sensors         Control-fitted    Hidden-target          Dependence-aware             Weak-label fusion
   X (1) , X (2) ; mask M   graph residuals   anchor matching       joint residual evidence       mechanism scores Tni



                            Expert graph G0                           Held-out controls        Qualified global
                            candidate DAGs                             null calibration       control-null alarm


Figure 1: Schematic of the MICoRe-FUSE research workbench. The graph-alternative
branch and conformal module are separately evaluated components; the main initial
comparison evaluates dependence-aware binary any-intervention detection, while V3 targets
mechanism-level scores. This is an algorithm diagram, not evidence of successful real-world
validation.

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
                                                                .          (3)
                                           σbi
The implemented regressors are Ridge(alpha=3.0, fit_intercept=False)
on parent values, parent squares and a constant, fitted on training controls
observed in view v. Standardization uses the in-sample residual mean and
population residual standard deviation, floored at 0.10. The static residual
covariance is
                                                                (                             )
    Σ
    b = 0.8 Cov
      i                         ri ) + 0.2 diag Covtrain,M =(1,1) (bri ) + 0.10I2 .
                train,M =(1,1) (b                                                                                        (4)
                    (v)
Crucially, rbni is an observation-space proxy, not the exogenous structural
               (0)
disturbance ϵni + Sni Rni . Conditioning on noisy or nonlinearly transformed
observed parents does not exactly block upstream causal paths, and a missing
parent edge can shift a non-intervened child’s residual. The simulator’s latent
Markov property is not itself contradicted; the measurement-error mismatch
must be evaluated separately. The model obtains a two-component residual
                (1) (2)
vector rni = (rbni , rbni )⊤ . A shrinkage covariance estimated on controls models
cross-source dependence while stabilizing small-sample calculations.

5.2. Hidden-target anchor matching
    Each anchor regime is generated with a dominant, unknown mechanism.
For anchor a and mechanism i, an empirical residual-shift score is formed from

                                                        9
<PARSED TEXT FOR PAGE: 10 / 36>
magnitude changes across observed views. The exact matching weights are
                                (v)
Wai = 2v=1 meann∈a:Mnv =1 rbni . A maximum-weight one-to-one Hungarian
        ∑

assignment matches anchors to mechanisms. This requires equal-size, pre-
dominantly single-target, separable anchor regimes; partial/multiple/unequal
coverage is not handled by the frozen implementation. This matching uses
residual shifts, not the hidden simulator target identifiers. Each assigned an-
chor mean determines δbiv , clipped into [−5, 5] and with its absolute magnitude
floored at 0.60. Signed symmetric alternatives ±δbi are mixed with weights 1/2;
τ 2 = 1.7 is fixed rather than inferred. Anchor compliance attenuates empirical
means, and signed intervention heterogeneity may cancel the shift. These
tuning constants are held fixed for the published V3 execution. The design
presupposes a mechanism-diverse anchor panel; when these assumptions fail,
an assignment may be ambiguous or incorrect.

5.3. Dependence-aware residual evidence and missing sources
    For mechanism i, denote the indices of observed sources by On = {v :
Mnv = 1}. A Gaussian null and a symmetric shift alternative give a joint
residual likelihood ratio,
             1
            φ(rni,On ; δi,On , Σi,On On + τ 2 I) + 21 φ(rni,On ; −δi,On , Σi,On On + τ 2 I)
Lni = log 2                                                                                 ,
                                       φ(rni,On ; 0, Σi,On On )
                                                                                         (5)
where φ(·; µ, Σ) is a Gaussian density. The full covariance captures source
dependence. The independence control replaces the covariance with its
diagonal, and individual-view controls use one observed component only.
Equation (5) computes the observed Gaussian marginal by selecting the
covariance submatrix; for a one-view mask the joint and independent likelihood
scores are mathematically identical. The separately trained logistic feature
head does use zero-filled missing residual features together with explicit
availability flags. Therefore analytic likelihood marginalization does not
imply that the complete system uses no zero imputation.
    The V3 fuse_anchor model additionally fits a regularized logistic inter-
action head on signed and absolute residuals, squared terms, their product,
the joint evidence Lni and availability indicators. For each mechanism i, the
actual ten-column feature vector is
                                                                                         (v)
      ϕni = (u0 , u1 , |u0 |, |u1 |, u0 u1 , u20 , u21 , Lni , Mn0 , Mn1 ),   uv = Mnv rbni .   (6)
The head fits balanced logistic regression with C = 0.2 on control samples
versus its assigned anchor regime. For each mechanism, the head distinguishes

                                                  10
<PARSED TEXT FOR PAGE: 11 / 36>
control samples from samples in its assigned anchor environment. Both the
proposed head and the original weak_logistic comparator use the same
weak regime supervision but not identical features: the original comparator
receives masked raw sensor channels and availability indicators. The post-
review study adds a strictly feature-matched logistic head with the Gaussian
term deleted or replaced by a diagonal-covariance LLR. Neither sees the true
Sni during fitting. Consequently, their output should be called an intervention
score, not a calibrated probability of individual compliance.

5.4. Fallible graph knowledge
    The graph-stress branch creates a finite family of DAGs around the
supplied expert graph by preregistered additions, deletions or mixed edits.
Each candidate is fitted on controls; its validation-control residual diagnostics
and an edit penalty produce normalized nonnegative weights qk . A possible
aggregate score is
                            K                           K
                            ∑         (k)               ∑
                   T ni =         qk Tni ,    qk ≥ 0,         qk = 1.            (7)
                            k=1                         k=1

The implemented weight uses qk ∝ exp(−ℓk + minj ℓj ) after clipping loss
differences at 80, with
       1 ∑[          b (k) + mean           (k)
                                                                   ]
                                                  b (k) )−1 rb(k) } + 0.03∥G − G ∥ .
ℓk =         log det Σ i                  bni )⊤ (Σ
                                  n∈val {(r         i         ni            k   0 0
       d i
                                                                                  (8)
The weights are heuristic observational validation scores, not posterior prob-
abilities of the true graph; equivalent or supergraph candidates need not
be distinguished by control residuals. The preliminary wrong-prior diagnos-
tic did not show a gain from graph averaging. Expanded corrupted-graph
experiments remain part of the V3 plan.

5.5. Inductive support and control-null calibration
    The original N11 method does not invoke support adaptation, although a
disjoint support partition is generated. In N18, only δiv changes: the clipped
                                                      ′
unlabeled-support residual mean δ̃iv is blended as δiv  = (1 − wv )δiv + wv δ̃iv ,
where wv = 0.40 nv /(nv + 32) and nv counts observed support samples in
view v. The learned regression and logistic-head coefficients remain frozen.
At evaluation, only a disjoint, unlabeled support subset from a new regime

                                             11
<PARSED TEXT FOR PAGE: 12 / 36>
may modify explicitly allowed residual-shift parameters. The representation,
control regressors and graph selection must not ingest final query labels
or observations during fitting. For a fixed score, control-calibration values
       Ncal
{Lcal
   mi }m=1 yield upper-tail conformal ranks
                                    ∑Ncal    cal
                               1+     m=1 1{Lmi ≥ Lni }
                       pni =                              .                (9)
                                       Ncal + 1
Under exchangeable calibration/test global controls, a Bonferroni-style alarm
mini pni ≤ α/d can limit the global-control familywise false-alarm probability
at α when the scoring rule and selection protocol are fixed appropriately. The
calibration and query scores must both be evaluated with the same support-
adapted scoring function if adaptation is used. Alternatively a sample-level
maximum score An = maxi Tni can be calibrated as pglobal   = [1 + m 1{Acalm ≥
                                                                 ∑
                                                     n
An }]/(Ncal + 1) under the global control-null exchangeability condition; this
avoids Bonferroni resolution loss but does not provide node-level intervention-
conditional guarantees. It does not establish mechanism-specific null control
conditional on other intervened mechanisms, nor protection under control
shift [23, 26].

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
head is trained with weak environment-level anchor membership information.
For fairness, the weak-logistic comparator may use the same supervision.
Conditional model selection must use only predefined training/validation
splits. Final intervention-response truth Sni is evaluation-only information;

                                        12
<PARSED TEXT FOR PAGE: 13 / 36>
it is forbidden from regression fitting, anchor assignment, graph weighting,
support-set adaptation and calibration.
    For a new intervention regime, the learning code may adapt only prede-
clared parameters to an unlabeled support subset; query rows remain held out.
Individual sample IDs and reproducible source hashes are recorded, and all
methods operate on identical world and query splits. Explicit negative-control
tests attempt to inject forbidden labels and duplicate IDs into training rou-
tines. Nevertheless, passing canary tests is not the same as mathematically
proving the absence of leakage across every execution path. The accompany-
ing re-execution archives now contain the twelve full N11 PAPER worlds and
other original PAPER-mode notebook calculation cells; original notebook
front-end execution and physical data validation are not asserted.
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
AUPRC. The earlier manuscript also reported per-seed and aggregate out-
comes without a recovered complete collection of paired baseline execution

                                      13
<PARSED TEXT FOR PAGE: 14 / 36>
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
N19 is a strict real-data provenance gate, not a completed physical experiment.
N20 provides oracle-only diagnostics; N21 is the manuscript evidence-freeze
aggregate.
    The new N11 results report pooled and node-macro support AUPRC,
intervention ranking accuracy (IRA), AUROC, baseline prevalence, runtime
and paired seed-level differences. Binary any-intervention AUPRC will be
explicitly secondary. Results from any future nonlinear-image representation
model must be reported under a distinct compatible protocol rather than
blended with the current indexed-sensor experiment.

8. Results available at manuscript preparation
8.1. Preliminary binary intervention detection
    Table 2 reports the directly archived preliminary metrics. Joint scoring
gives the highest mean binary AUPRC among the four prototype meth-

                                      14
<PARSED TEXT FOR PAGE: 15 / 36>
Table 2: Preliminary FUSE results: binary any-intervention detection, not sample–
mechanism localization (three seeds × three novel regimes). Higher is better.
Method                                                                Mean binary AUPRC             Mean AUROC
Joint dependence-aware residual scoring                                          0.929044                        0.833711
Independent residual scoring                                                      0.928340                      0.836362
View 1 only                                                                       0.916672                       0.806204
View 2 only                                                                       0.914394                       0.796878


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
(Fig. 3). At the seed level, the mean difference changes sign between runs: the
three mean differences are approximately +0.00454, −0.00132 and −0.00111
for seeds 11, 23 and 37. The three seeds are too few for robust generalization
or inferential claims, and the nested regimes should not be treated as nine
independent training replications.

                                                                 15
<PARSED TEXT FOR PAGE: 16 / 36>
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
and 180 test-control observations per trial. Exchangeable controls had mean
false-alarm rate 0.098 (trial-to-trial standard deviation about 0.030); shifted
controls reached 0.304 (standard deviation about 0.042). The displayed
standard deviations describe the particular repeated simulation trials and
are not a claim of exchangeability or robustness across unrelated physical
environments.

                                                 16
<PARSED TEXT FOR PAGE: 17 / 36>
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
0.7019 ± 0.2036, with learned-graph F1 remaining zero. These observations
led to the graph-supplied MICoRe-KG model.
    The MICoRe-KG manuscript reported, over ten synthetic seeds, support
AUPRC 0.559 ± 0.210, latent MCC 0.811 ± 0.074, IRA 0.602 ± 0.213 and
ECE 0.259 ± 0.112. Its supplementary seed rows are arithmetically con-
sistent with these aggregates. Nevertheless, original complete per-method

                                         17
<PARSED TEXT FOR PAGE: 18 / 36>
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



                                                                                                                 18
<PARSED TEXT FOR PAGE: 19 / 36>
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
AUPRC values 0.575, 0.584, 0.596, 0.592, 0.587, respectively. This nearly flat
pattern was not shown to arise from a leak-free adaptation to a new inter-
vention regime. The reported sample-size diagnostic was also nonmonotonic:
0.911, 0.912, 0.710, 0.559 at 200, 500, 1000, 1600 samples per environment. The
latter result demands investigation of optimization or evaluation changes; it
is not evidence of a conventional learning curve.

                                          19
<PARSED TEXT FOR PAGE: 20 / 36>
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




                                                                                     20
<PARSED TEXT FOR PAGE: 21 / 36>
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

8.5. Executed twelve-world mechanism localization (N11)
     The original frozen N11 simulator, model definitions, seed list and paper-
mode settings were retained. The study was re-executed with a memory-
efficient streaming executor that writes an independent CSV, gzip-compressed
sample-by-mechanism predictions and split/graph SHA-256 audit for each
seed. Every one of the twelve preselected world seeds finished. This was
a reproduction of the original calculation protocol, not a claim that the
unmodified Jupyter front-end was itself executed. The original source and its
core hash are supplied with the package. For each world the query cohort
has 900 intervention-regime and 900 control-regime samples, each with eight
mechanisms; labels are the simulator’s actual samplewise intervention support,
not simply regime targets.
     The fusion head averages 0.6240 support AUPRC against 0.6188 for weak
logistic regression, a paired difference of +0.0052 (world-resampling percentile
95% CI −0.0049 to +0.0157; two-sided paired t-test p = 0.362; Wilcoxon
p = 0.470). It wins on 8 of 12 worlds. A Gaussian-only comparison instead
yields joint AUPRC 0.5070 and independent AUPRC 0.5050, a difference
of +0.0020. Thus the large gain of the trained head over either Gaussian
score alone is not evidence that covariance-aware Gaussian fusion caused
the gain. All twelve synthetic anchor permutations were recovered correctly;
this favorable result reflects mechanism-diverse strong anchor regimes and
does not establish matching reliability under missing or multi-target physical
anchors.



                                      21
<PARSED TEXT FOR PAGE: 22 / 36>
Table 5: New full PAPER-mode N11 results. Mean ± sample SD across 12 independent
synthetic worlds, not across the 14,400 dependent sample–mechanism pairs per world.
Positive prevalence is 0.0821 on average.
Method                                                                 Pooled support AUPRC                     Node-macro AUPRC                                  IRA
Fusion head                                                                            0.6240 ± 0.0231                                        0.8610          0.7906
Weak logistic                                                                          0.6188 ± 0.0327                                        0.8598          0.7876
Joint Gaussian                                                                         0.5070 ± 0.0262                                        0.7801          0.7033
Independent Gaussian                                                                   0.5050 ± 0.0243                                        0.7810          0.7011
View 0                                                                                 0.4995 ± 0.0256                                        0.7763          0.6966
View 1                                                                                 0.4978 ± 0.0226                                        0.7769          0.6966
Raw residual                                                                           0.5056 ± 0.0239                                        0.7809          0.7022
No anchor                                                                              0.4430 ± 0.0822                                        0.7768          0.6584
No graph                                                                               0.4328 ± 0.0799                                        0.7294          0.6573




                                   0.7                                                                              Approx. random AP = positive prevalence (0.082)
   Pooled sample-mechanism AUPRC




                                   0.6

                                   0.5

                                   0.4

                                   0.3

                                   0.2

                                   0.1

                                   0.0
                                              ad                stic                 ian                 t          0                 1               ph
                                          n he             logi                uss                   den     View              View                gra
                                        io             k                   t Ga                   pen                                         No
                                     Fus           Wea                 Join                Inde



Figure 8: Mechanism-level average precision from all twelve frozen N11 worlds. Error bars
are descriptive 95% t intervals for world-level means; the dashed random-ranking reference
equals mechanism support prevalence. Intervals do not account for source-model selection.




                                                                                                    22
<PARSED TEXT FOR PAGE: 23 / 36>
                                                                                                                     Fusion head - weak logistic
                              0.04                                                                                   Joint Gaussian - independent
   Paired AUPRC difference




                              0.03

                              0.02

                              0.01

                              0.00

                             −0.01

                             −0.02


                                       09     13     19     21        31         33     39       49        51        61         63         69
                                     10     10     10     10     10           10     10       10      10        10         10         10
                                                                           Independent world seed



Figure 9: World-level paired differences for the original N11 model. The leading weak-
supervision comparator is effectively tied; Gaussian-only covariance scoring yields consider-
ably smaller differences.


8.6. Post-review supervision-matched falsification study
     After the original 12-world protocol had been specified, separate ex-
ploratory baselines were added without changing the frozen V3 core: (i)
a logistic head receiving exactly the same signed/absolute/squared resid-
ual features but no Gaussian LLR; (ii) the identical head with the LLR
recomputed using diagonal covariance, keeping every other feature and weak
training label unchanged; (iii) a histogram gradient-boosted classifier on the
original fusion feature vector with the same assigned control-versus-anchor
supervision; and (iv) a histogram gradient-boosted classifier on concatenated
masked raw sensor channels and the same weak labels. The fitted models
never receive actual samplewise mechanism labels. These tests are post-review
exploratory, not substitutes for the preregistered N11 comparators, and the
HGB hyperparameters have not been established as globally optimal. The
first 12 seeds reproduce the already-seen original worlds, while eight further
PAPER seed identifiers were used for additional evaluation.
     The joint LLR contributes no measurable mean improvement in this
synthetic protocol once matched residual features and weak labels are retained;
conclusions that dependency-aware Gaussian pooling explains the learned
head’s favorable performance are therefore unsupported. Stronger externally
implemented SCM attribution and carefully tuned nonlinear baselines are
still required.


                                                                               23
<PARSED TEXT FOR PAGE: 24 / 36>
Table 6: Mechanism AUPRC for the post-review matched-feature ablations (means over
independent worlds). The extra eight seeds were not used to fit the baseline models.
Differences on these worlds are still exploratory, not external physical confirmation.
                                              Approach                                                            Original 12             Additional 8
                                              Original joint-LLR logistic head                                          0.62397                      0.60934
                                              Same head, independent LLR                                                0.62400                      0.60938
                                              Same head, LLR removed                                                    0.62399                      0.60935
                                              Gradient boosting, same features                                          0.59516                      0.58393
                                              Gradient boosting, early raw fusion                                       0.55884                      0.53844




                                        0.8
   Paired AUPRC difference (× 1,000)




                                        0.6

                                        0.4

                                        0.2

                                        0.0

                                       −0.2

                                       −0.4

                                       −0.6         Joint LLR minus independent LLR
                                                    Joint LLR minus no LLR
                                       −0.8
                                               09


                                                     13


                                                           19


                                                                 21


                                                                       31


                                                                             33


                                                                                   39


                                                                                          49


                                                                                                51


                                                                                                      61


                                                                                                            63


                                                                                                                  69


                                                                                                                        87


                                                                                                                              91


                                                                                                                                    93


                                                                                                                                          97


                                                                                                                                                03


                                                                                                                                                      09


                                                                                                                                                            17


                                                                                                                                                                  23
                                              10


                                                    10


                                                          10


                                                                10


                                                                      10


                                                                            10


                                                                                  10


                                                                                         10


                                                                                               10


                                                                                                     10


                                                                                                           10


                                                                                                                 10


                                                                                                                       10


                                                                                                                             10


                                                                                                                                   10


                                                                                                                                         10


                                                                                                                                               11


                                                                                                                                                     11


                                                                                                                                                           11


                                                                                                                                                                 11




                                                                                       Original 12 seeds | additional 8 seeds



Figure 10: Near-zero contribution of the joint Gaussian likelihood feature after holding
the weakly supervised logistic head and residual interactions fixed. The vertical separator
divides the original twelve and additional eight worlds.




                                                                                                     24
<PARSED TEXT FOR PAGE: 25 / 36>
8.7. Directly tested residual propagation and cross-view parent proxy
    A separate development-seed diagnostic intervened with full compliance
and effect strength 3.5 on a parent having at least two outgoing edges.
The control-derived 99th-percentile threshold was applied to the maximum
absolute standardized observed residual of each unperturbed direct child. This
is a diagnostic of proxy-residual propagation, not a mechanism-wise type-I
guarantee and not a measure of calibration on physical sensors. True latent
disturbances were reconstructed with simulator coefficients for a quarantined
oracle-only diagnostic.

Table 7: False child-residual alarms averaged over distinct direct-child edges across five
development worlds; the intervened parent was the highest-outdegree node in each world.
No child was directly intervened upon.
                                                   Condition                                                                                  Child alarm rate
                                                   Control child, observed residual                                                                                 1.00%
                                                   Correct candidate DAG, observed residual                                                                         2.00%
                                                   One actual parent edge omitted, observed residual                                                                9.09%
                                                   Exact latent structural noise (oracle only)                                                                      1.12%
    Unperturbed-child 99th percentile alarms (%)




                                                   12


                                                   10
                                                                                                                              9.1%

                                                    8


                                                    6


                                                    4

                                                                                                2.0%
                                                    2
                                                                     1.0%                                                                                    1.1%

                                                    0
                                                                  seline                    d gra
                                                                                                 ph                        ted                            ual
                                                             ol ba                     pplie                       ge de
                                                                                                                         le                        t resid
                                                        Contr                     ct su                      ue ed                            laten
                                                                            Corre                      One tr                        Oracle




Figure 11: False downstream mechanism alarms in a specifically targeted stress experiment.
The graph-edge deletion is an evaluated counterexample to treating noisy observation-space
residuals as exogenous interventions.

   The observed correct-graph child alarm rate is close to but above its control
threshold; removing one real parent edge substantially increases spurious

                                                                                                         25
<PARSED TEXT FOR PAGE: 26 / 36>
downstream alarms. Exact latent noise avoids the majority of this effect,
but is an oracle quantity and cannot be used as a valid deployed baseline.
A control-fitted exploratory alternative that uses paired parent channels in
a ridge predictor attained a small apparent gain on five development seeds
(+0.0014 AUPRC); on twelve fresh held-out worlds it was slightly worse than
the original (0.62077 vs. 0.62119), so it is not adopted as a demonstrated fix.
Observation-space residual attribution remains an unresolved validity risk.

8.8. Other newly executed PAPER-mode modules
    Original N10 passed eleven predeclared protocol guards. Original N12
tested ten world seeds under its own paper-scale setup: the fusion head
and weak-logistic AUPRCs were 0.6029 and 0.6036, while permuting one
source across paired query samples reduced the Gaussian-score AUPRC to
0.2307 (a deliberately destructive negative control, not an isolating test of
source dependence). In original N17 at nominal α = 0.05, mean familywise
control alarms were 0.0493 with matched full observation, 0.0651 with 30%
requested dropout, and 0.1341 at maximum nuisance shift without dropout;
these are empirical, assumption-dependent measurements, not a calibration
repair. Original N18 on ten worlds gave 0.529 pooled AUPRC with a frozen
Gaussian score at k = 0 and 0.543 after the designated unlabeled support
update at k = 128; this adapts only the alternative shift parameter, not
the fitted weak-label head. Original N20 used the synthetic true DAG as
a graph-only oracle comparator: at four corrupted expert-graph edges, its
mean AUPRC was 0.515 against 0.503 with the supplied graph; there was no
oracle latent information in this specific score. These notebook settings differ
from N11 and must not be merged into one pooled test.
    The remaining original PAPER-mode scaling and stress suites were also
run: N13 (768 method-condition rows), N14 (600 method-condition rows),
N15 (2,880 method-condition rows) and N16 (3,750 method-condition rows).
Their complete conditional tables are retained in the companion results
archive. N13 mean AUPRC for the fusion head declines from 0.745 at d = 4
to 0.474 at d = 16, but mechanism prevalence changes with dimension, so
this cannot be read as a pure sample-complexity result. N14 graph averaging
averages 0.4466 AUPRC, versus 0.4501 for the supplied graph and 0.4634
for an evaluation-only oracle graph over its full settings grid; the heuristic
ensemble does not outperform the supplied graph. N15 at requested mask
rate 0.70 yields mean AUPRC 0.4746 for the fusion head and 0.4897 for joint
Gaussian scoring, challenging robustness of the learned head under severe

                                      26
<PARSED TEXT FOR PAGE: 27 / 36>
dropout. N16 fusion-head average precision rises from 0.3742 at compliance
0.2 to 0.5803 at compliance 1.0, but changing positive prevalence affects
this comparison. The N21 master evidence-freeze calculation found all ten
required synthetic outputs, reported paired multiplicity-corrected tests, and
explicitly marked journal readiness as false because the physical pairing
gate remains unverified. These conditions reuse the simulator but change
dimension, graph, missingness or intervention intensity; aggregates across
noncomparable settings are not primary endpoints.

8.9. Current evidence boundary and physical validation
    The twelve-world mechanism endpoint is now executed, but the leading
weak-supervision advantage is inconclusive, and the matched ablation finds
negligible incremental value for covariance-aware LLR inputs. The origi-
nal N19 is a strict data-manifest validation adapter: no authentic two-view
mechanism-indexed physical data or condition-level label protocol was fur-
nished, so no real-world model evaluation has been executed. The final N21
manuscript evidence freeze cannot establish a journal-ready result while that
validation and an external SCM baseline remain outstanding. The results
above describe synthetic worlds with built-in mechanism channel alignment,
not general nonlinear causal representation identification.

9. External datasets and physically grounded benchmark design
    A serious multisource information-fusion claim needs independently mea-
sured input streams, with a documented sample/time pairing key and ground-
truth semantics appropriate for the chosen endpoint. Two benchmark families
provide complementary opportunities. The Causal Chambers light tunnel has
controlled actuator interventions, numerical sensors and camera observations,
and published causal models [22]. The PRONTO heterogeneous process
benchmark combines process measurements, ultrasonic/pressure streams,
alarms and video across induced-fault conditions [27]. They should not be
treated as interchangeable supervised localization datasets.
    For Causal Chambers, the unstructured RGB camera and numerical sensor
variables cannot simply be asserted to be two complete d-channel redundant
mechanism views. A prespecified physical image-region-to-node map, or
restricted subset of genuinely redundant indexed channels, must be defined
and audited before inference. PRONTO’s high-frequency ultrasonic streams
and slower process tags require a documented synchronization/windowing

                                     27
<PARSED TEXT FOR PAGE: 28 / 36>
Table 8: Candidate physical evaluations. No MICoRe-FUSE numerical result on either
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


policy; its episode-level faults do not automatically furnish one single-target
anchor per graph node. No physical ROC/AUPRC is presented. For Causal
Chambers, the first task should be intervention-condition or actuator-target
ranking using genuine paired measurements, not an unsupported claim of
sample-specific compliance. If a dataset cannot establish an independent
response label for each sensor mechanism, the endpoint must be renamed
accordingly. PRONTO can test whether covariance-aware residual fusion
improves fault detection and diagnosis with genuine heterogeneous views,
but its induced-fault labels may not identify a unique instantaneous causal
mechanism. Across both sources, use run-level rather than random-row splits,
record allowed input variables, and compare sensor-only, early/late fusion,
matched supervised baselines and a graph-free model. External CRL baselines
such as CITRIS are meaningful only under matching input and supervision
requirements [7, 5].

10. Discussion
    New 12-world mechanism-localization results reinforce the central limita-
tion: the trained residual-interaction head and the strong weakly supervised
logistic comparator are tied within world-level uncertainty, and removing
the covariance-aware Gaussian LLR feature leaves performance effectively
unchanged. The evidence does not support novelty or performance superi-

                                           28
<PARSED TEXT FOR PAGE: 29 / 36>
ority specifically attributable to covariance-aware fusion. The post-review
HGB controls are useful fixed baselines but do not replace an externally
implemented DoWhy-GCM attribution method or a properly tuned nonlinear
comparison. The preliminary result is narrower than the original project
aspiration. Multiple observations can be fused within a graph-residual model,
but a higher detection score relative to a single view does not prove that
dependence-aware fusion is necessary. The leading comparison—joint against
independent scoring—differs by less than one thousandth of average precision,
and the alternative performs marginally better in AUROC. The newly com-
pleted mechanism-level experiments provide those internal controls and find
no compelling advantage over the weakly supervised logistic comparator. An
independent external SCM attribution baseline remains to be implemented.
    The experiment also distinguishes three kinds of uncertainty. First, mea-
surement uncertainty arises from source dependence and missing channels.
Second, structural uncertainty arises from an imperfect expert DAG and
cannot be removed by graph-weight normalization alone. Third, decision
uncertainty arises when a high residual score triggers an alarm. The observed
false-alarm increase under control shift demonstrates that a fixed conformal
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
Synthetic-only evidence. All numerical FUSE results presented here derive
from synthetic paired sources, not physically independent sensor systems.
Their shifts, masks and nuisance processes are under simulator control. A
second synthetic rendering must never be described as a distinct real mea-
surement modality.

                                     29
<PARSED TEXT FOR PAGE: 30 / 36>
Nonidentifiability and channel indexing. Mechanism-channel correspondence
is built into the data. The current model does not inherit general nonlinear
identifiability guarantees from prior CRL methods [2, 4].

Supervision and baseline fairness. Anchor regime membership is available to
the learned fusion head; it must likewise be available to the logistic baseline.
Performance gains may arise from that supervision rather than cross-source
dependence.

Incomplete replication. The historical three-world binary prototype and newly
completed twelve-world mechanism benchmark are separate protocols; their
sample prevalence and endpoints differ. Twelve synthetic worlds now quan-
tify the main effect but not physical transfer or statistical superiority over
the weakly supervised baseline. The prior MICoRe-KG aggregates are not
reproducible from recovered complete per-method execution records.

Selection, calibration and shift. The graph prior, training masks and calibrated
score must remain frozen independently of final query labels. Conformal
validity is global-control-specific and exchangeability-qualified; the observed
shifted-control failure is material.

Physical labels. A chamber’s commanded intervention target need not equal
a binary per-sample response. Any real-data ground-truth claim requires a
documented operational definition and measurement source.

12. Research completion plan
    The original N11 study has now been executed on its twelve reserved
PAPER seeds and all methods’ per-sample mechanism scores, query support
labels, split IDs and frozen source hashes have been archived. The study
must report independent-world seedwise differences of fuse_anchor against
weak_logistic and independent source scoring, with uncertainty intervals
rather than significance claims from pooled rows alone. A positive mean gain
with large uncertainty or strong failures in some worlds should be reported
as inconclusive.
    Next, the completed N12–N18 and N20 original PAPER-mode suites and
post-review falsification studies quantify the contributions of the graph, an-
chors, cross-source interaction terms, missing-view marginalization, covariance
modeling, support-set adaptation and calibration. Planned stress conditions

                                      30
<PARSED TEXT FOR PAGE: 31 / 36>
include d = 4, 8, 12, 16; different training volumes; addition, deletion and
mixed graph errors; MCAR, MAR and MNAR; varying source correlations;
one-, two- and four-target regimes; and low compliance or effect strength.
All numerical claims are tied to explicit synthetic worlds. Original notebook
stress conditions and post-review methods are separate evidence streams and
must not be mischaracterized as a single preregistered superiority test.
    Finally, physical evaluation requires two genuinely measured, appropriately
paired modalities and a verified sample/run manifest. Causal Chambers is
a candidate source, not a completed benchmark [22]. Any noncompatible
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
CSVs, plotting source, and vector PDF plots so their arithmetic can be
checked independently. The accompanying results archive now contains
the re-executed N11 full PAPER calculation protocol, additional PAPER
experiment cells and post-review controls, each with settings and SHA-256
manifests. A separate copy of the notebooks was preconfigured to launch
in PAPER mode; a configuration edit is not an observed experiment; new
V3 efficacy point estimates appear in the new V3 evaluation section. Any
new method tuned after observing the reserved N11 results requires fresh
untouched seeds or physical held-out runs; the additional eight exploratory
worlds do not turn prior method selection into a preregistered claim.

14. Conclusion
   MICoRe-FUSE supplies an auditable, mechanism-indexed synthetic
framework for testing graph-conditioned multisource residual attribution.



                                       31
<PARSED TEXT FOR PAGE: 32 / 36>
Full twelve-world frozen N11 execution establishes per-sample mechanism-
localization performance, but the proposed trained fusion head is statistically
indistinguishable from an original weakly supervised logistic comparator, and
feature-matched post-review ablations indicate negligible added value from
its covariance-aware LLR component. A separate graph deletion diagnostic
exposes spurious downstream intervention evidence from observation-space
residuals, underscoring that observed residuals should not be identified
with latent exogenous structural disturbances. Completed additional
PAPER-mode stress tests quantify graph, support and control-calibration
sensitivities. These are informative negative or boundary-condition findings,
not a validated Information Fusion superiority claim. Authentic physical
channel mapping, an independently implemented external SCM attribution
baseline, stronger model-family tests and a fresh confirmation after any
redesigned method remain necessary before journal submission.

Declarations
Funding. To be completed by the authors before submission.
Competing interests. To be confirmed by the authors before submission.
Data and code availability. Historical source notebooks and archived
CSV-level prototype results, together with full N11 re-execution records and
post-review study scripts, have been preserved in the research project. The
current public repository may describe an older model; an anonymous, version-
locked release of the FUSE implementation, processed data manifests and a
completed and audited physical-data evaluation is required before submission.
No physical benchmark results are claimed.
Ethics. The results reported in this draft use synthetic experimental data;
any future physical or human-derived dataset requires dataset-specific ethics
and license review.
Author contributions. Withheld pending the finalized author list and
contribution confirmation.

References
 [1] I. Khemakhem, D. Kingma, R. Monti, A. Hyvärinen, Variational autoen-
     coders and nonlinear ICA: A unifying framework, in: Proceedings of
     AISTATS, PMLR 108, 2020, pp. 2207–2217. https://proceedings.ml
     r.press/v108/khemakhem20a.html.

                                      32
<PARSED TEXT FOR PAGE: 33 / 36>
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

[4] B. Varıcı, E. Acartürk, K. Shanmugam, A. Kumar, A. Tajer, Score-
    based causal representation learning: Linear and general transformations,
    Journal of Machine Learning Research 26 (112) (2025) 1–90. https:
    //www.jmlr.org/papers/v26/24-0194.html.

[5] J.L. Gamella, S. Bing, J. Runge, Sanity checking causal representation
    learning on a simple real-world system, in: Proceedings of ICML, PMLR
    267, 2025, pp. 18143–18169. https://proceedings.mlr.press/v267/g
    amella25a.html.

[6] B. Varıcı, E. Acartürk, K. Shanmugam, A. Tajer, Linear causal rep-
    resentation learning from unknown multi-node interventions, in: Ad-
    vances in Neural Information Processing Systems 37, 2024. https:
    //proceedings.neurips.cc/paper_files/paper/2024/hash/ca7
    0528fb11dc8086c6a623da9f3fee6-Abstract-Conference.html.

[7] P. Lippe, S. Magliacane, S. Löwe, Y.M. Asano, T. Cohen, S. Gavves,
    CITRIS: Causal identifiability from temporal intervened sequences, in:
    Proceedings of ICML, PMLR 162, 2022, pp. 13557–13603. https://pr
    oceedings.mlr.press/v162/lippe22a.html.

[8] X. Han, S. Absar, L. Zhang, S. Yuan, Root cause analysis of anoma-
    lies in multivariate time series through Granger causal discovery, in:
    International Conference on Learning Representations, 2025. https:
    //proceedings.iclr.cc/paper_files/paper/2025/hash/6fde9647
    9648d71e4fd9724374bf76eb-Abstract-Conference.html.



                                    33
<PARSED TEXT FOR PAGE: 34 / 36>
 [9] T. Chen, K. Bello, F. Locatello, B. Aragam, P. Ravikumar, Identifying
     general mechanism shifts in linear causal representations, in: Advances
     in Neural Information Processing Systems 37, 2024. https://proceedi
     ngs.neurips.cc/paper_files/paper/2024/hash/4ae163cb8788970
     e53b4fd9578141139-Abstract-Conference.html.

[10] J. Brehmer, P. de Haan, P. Lippe, T. Cohen, Weakly supervised causal
     representation learning, in: Advances in Neural Information Processing
     Systems 35, 2022. https://proceedings.neurips.cc/paper_files/p
     aper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-C
     onference.html.

[11] K. Budhathoki, D. Janzing, P. Blöbaum, H. Ng, Why did the distribution
     change?, in: Proceedings of AISTATS, PMLR 130, 2021, pp. 1666–1674.
     https://proceedings.mlr.press/v130/budhathoki21a.html.

[12] K. Budhathoki, L. Minorics, P. Blöbaum, D. Janzing, Causal structure-
     based root cause analysis of outliers, in: Proceedings of ICML, PMLR
     162, 2022, pp. 2357–2369. https://proceedings.mlr.press/v162/b
     udhathoki22a.html.

[13] P. Blöbaum, P. Götz, K. Budhathoki, A.A. Mastakouri, D. Janzing,
     DoWhy-GCM: An extension of DoWhy for causal inference in graphical
     causal models, Journal of Machine Learning Research 25 (147) (2024)
     1–7. https://www.jmlr.org/papers/v25/22-1258.html.

[14] W.R. Orchard, N. Okati, S. Garrido Mejia, P. Blöbaum, D. Janzing,
     Root cause analysis of outliers with missing structural knowledge, in:
     Advances in Neural Information Processing Systems 38, 2025. https:
     //proceedings.neurips.cc/paper_files/paper/2025/hash/ec87c
     cda449e853c2876093d682cf3a5-Abstract-Conference.html.

[15] J. Kuipers, G. Moffa, The interventional Bayesian Gaussian equivalent
     score for Bayesian causal inference with unknown soft interventions, in:
     Proceedings of Causal Learning and Reasoning, PMLR 275, 2025, pp.
     772–791. https://proceedings.mlr.press/v275/kuipers25a.html.

[16] Monitoring multivariate process using improved independent component
     analysis–generalized likelihood ratio strategy, IFAC-PapersOnLine 53 (1)
     (2020) 392–397. https://doi.org/10.1016/j.ifacol.2020.06.066.

                                     34
<PARSED TEXT FOR PAGE: 35 / 36>
[17] X. Zhang, C. Song, W. Dai, H. Ali, J. Zhao, F. Gao, Knowledge-informed
     causal graph deviation network for industrial anomaly detection and root
     cause localization, IEEE Transactions on Cybernetics (2026), advance
     online publication. https://doi.org/10.1109/TCYB.2026.3743276.

[18] C.K. Assaad, I. Ez-Zejjari, L. Zan, Root cause identification for collective
     anomalies in time series given an acyclic summary causal graph with
     loops, in: Proceedings of AISTATS, PMLR 206, 2023, pp. 8395–8404.
     https://proceedings.mlr.press/v206/assaad23a.html.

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

[22] J.L. Gamella, J. Peters, P. Bühlmann, Causal chambers as a real-world
     physical testbed for AI methodology, Nature Machine Intelligence 7
     (2025) 107–118. https://doi.org/10.1038/s42256-024-00964-x.

[23] A.N. Angelopoulos, S. Bates, Conformal prediction: A gentle introduc-
     tion, Foundations and Trends in Machine Learning 16 (2023) 494–591.
     https://doi.org/10.1561/2200000101.

[24] O. Hennhöfer, M. Kirsch, C. Preisach, Conformal anomaly detection
     in Python: Moving beyond heuristic thresholds with nonconform, in:
     Proceedings of COPA, PMLR 329, 2026, pp. 613–632. https://procee
     dings.mlr.press/v329/hennhofer26a.html.

[25] X. Zheng, B. Aragam, P.K. Ravikumar, E.P. Xing, DAGs with NO
     TEARS: Continuous optimization for structure learning, in: Advances


                                       35
<PARSED TEXT FOR PAGE: 36 / 36>
    in Neural Information Processing Systems 31, 2018. https://proceedi
    ngs.neurips.cc/paper_files/paper/2018/hash/e347c51419ffb23
    ca3fd5050202f9c3d-Abstract.html.

[26] R.F. Barber, E.J. Candès, A. Ramdas, R.J. Tibshirani, Conformal pre-
     diction beyond exchangeability, The Annals of Statistics 51 (2) (2023)
     816–845. https://doi.org/10.1214/23-AOS2276.

[27] A. Stief, R. Tan, Y. Cao, J.R. Ottewill, N.F. Thornhill, J. Baranowski,
     A heterogeneous benchmark dataset for data analytics: Multiphase
     flow facility case study, Journal of Process Control 79 (2019) 41–55.
     https://doi.org/10.1016/j.jprocont.2019.04.009.




                                    36

