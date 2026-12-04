# Text extraction: MICoRe_KG_Complete_Manuscript_and_Supplement.pdf

Source ID: libfile_36283b65be7c8191b6524ef4224a6e08. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 24>
Knowledge-Guided Causal Residual Alignment for
Intervention-Localizable Representations under
Heterogeneous Perturbations
Agasthya Anirudh Badampudia,∗
aVellore Institute of Technology, Vellore, Tamil Nadu, India
Abstract
Causal representation learning seeks latent variables that preserve causal
semantics rather than only predictive or reconstructive information. This
requirement becomes particularly important under heterogeneous pertur￾bations, where only a subset of samples responds and intervention effects
may vary in magnitude. We introduce MICoRe-KG, a knowledge-guided
representation-learning framework that uses a supplied causal graph to define
mechanism-specific residuals, a small mechanism-diverse anchor panel to re￾solve latent mechanism correspondence, and an anchored Causal Intervention
Residual (CIR) mixture to score sample-specific intervention support. We
further introduce Intervention-Residual Alignment (IRA) as a localization
metric. In a ten-seed nonlinear synthetic benchmark with 1600 samples
per environment, MICoRe-KG attains MCC 0.811 ± 0.074, support AUPRC
0.559±0.210, non-anchor-regime AUPRC 0.547±0.192, and IRA 0.602±0.213.
Under the same graph and residual evaluator, the corresponding AUPRC
values are 0.380 ± 0.096 for ControlAE, 0.405 ± 0.106 for VAE, 0.191 ± 0.006
for iVAE, and 0.375 ± 0.096 for a residual-surprise baseline. MICoRe-KG
exceeds all four learned baselines on the primary AUPRC endpoint after
Holm correction (p ≤ 0.019), while an oracle-Z CIR upper bound reaches
0.990 ± 0.004, indicating that representation quality remains the dominant
bottleneck. Calibration is improved relative to most learned baselines but
remains imperfect (ECE 0.259 ± 0.112). Additional diagnostics expose sub-
∗Corresponding author
Email address: badampudi.agasthya2023@vitstudent.ac.in (Agasthya Anirudh
Badampudi)
<PARSED TEXT FOR PAGE: 2 / 24>
stantial seed variance, non-monotonic sample-size scaling, and sensitivity
to the supplied graph, which we report explicitly rather than interpreting
as robustness. An oracle-aligned counterfactual diagnostic reduces paired
no-intervention latent RMSE from 0.458 to 0.194 (55.7% mean reduction), but
is treated as exploratory because evaluation-only latent alignment precedes
residual inference. The resulting study positions MICoRe-KG as a transparent
knowledge-guided framework whose strongest current evidence is improved
intervention localizability, while clearly separating validated claims from the
inductive and real-data experiments still required for a final deployment claim.
Keywords: causal representation learning, prior knowledge, heterogeneous
interventions, causal residuals, intervention localization, knowledge-guided
learning
1. Introduction
High-dimensional observations are routinely compressed into latent rep￾resentations, but a statistically useful latent space need not preserve the
mechanism-level semantics required for intervention reasoning. This dis￾tinction matters in scientific and engineered systems: a representation may
reconstruct observations accurately or correlate with true factors while spread￾ing the effect of one physical perturbation across several latent coordinates.
Such a representation is difficult to use for diagnosis, mechanism attribution,
counterfactual analysis, or decision support.
Interventional causal representation learning (CRL) addresses this problem
by exploiting distribution changes across environments. Recent theory has
established identifiability and achievability results under diverse interventions,
unknown intervention targets, multi-node interventions, and general trans￾formations [5, 6, 7, 8, 9, 10]. These advances clarify when causal factors can,
in principle, be recovered. A complementary practical question remains less
developed: how should a representation be evaluated and trained when the sci￾entific objective is not merely factor recovery, but sample-specific intervention
localization under partial compliance and variable response strength?
A second practical consideration is that many domains already possess
causal structure. Biological signalling maps, engineered process diagrams,
fault trees, and expert causal models can encode higher-quality structural
knowledge than can be estimated from a modest high-dimensional dataset.
Knowledge-Based Systems has recently published both knowledge-guided
2
<PARSED TEXT FOR PAGE: 3 / 24>
causal discovery and causal-representation approaches that explicitly combine
prior structure with learning [13, 12, 14]. This motivates a knowledge-first
formulation: use trusted structure to define the semantics of mechanism
residuals, and learn a representation in which perturbation evidence localizes
to those residuals.
We propose MICoRe-KG. The method assumes a supplied directed
acyclic graph over latent mechanisms. A small set of anchor environments is
used to identify the correspondence between learned coordinates and graph￾defined residual mechanisms; each anchor has one dominant but hidden
mechanism, and the anchor mechanisms are distinct. After this alignment
step, an anchored residual mixture estimates sample-specific intervention
support and effect strength. Importantly, the present paper does not claim
stable end-to-end graph discovery, and unknown intervention targets alone
are not presented as the novelty.
The revised study is deliberately organized around a hierarchy of claims.
The confirmatory evidence is the ten-seed comparison of intervention localiz￾ability against matched learned baselines under a common supplied graph and
evaluator. Additional few-shot, graph-perturbation, heavy-tail, and counter￾factual experiments are reported as diagnostics because the current benchmark
is transductive over non-anchor observations and uses evaluation-only affine
alignment before residual scoring. This separation is intended to prevent
diagnostic experiments from being overstated as deployment guarantees.
The main contributions are:
1. A knowledge-guided CRL formulation in which a supplied causal graph
defines mechanism-specific residual semantics, avoiding an unstable learned￾graph claim.
2. An anchor-based residual-alignment procedure that resolves latent mecha￾nism correspondence without revealing anchor target identities.
3. An anchored Causal Intervention Residual mixture for sample-specific
heterogeneous response support and strength, together with Intervention￾Residual Alignment (IRA) for mechanism-level evaluation.
4. A ten-seed matched benchmark with VAE, iVAE, ControlAE, residual￾surprise, and oracle-Z CIR comparators; the primary AUPRC comparison
includes paired Wilcoxon tests, Holm correction, and effect sizes.
3
<PARSED TEXT FOR PAGE: 4 / 24>
5. Calibration, seed-stability, compliance, intervention-strength, sample-size,
multi-target, heavy-tail, graph-knowledge, and anchor-confidence diag￾nostics that expose where the current method is reliable and where it is
not.
6. A counterfactual residual-removal operator with an idealized exact-recovery
proposition and an explicitly exploratory oracle-aligned diagnostic.
2. Related work
2.1. Interventional causal representation learning
Ahuja et al. [5] established identifiability from intervention-dependent
support structure. Squires et al. [6] studied linear causal disentanglement
under interventions. Varici et al. developed general identifiability and score￾based achievability results [7, 9], including unknown multi-node interventions
[8]. Ng et al. [10] extended CRL to general environments under nonparametric
mixing. These works primarily address recovery and identifiability of latent
causal variables. MICoRe-KG instead focuses on the operational question of
whether perturbation evidence localizes to graph-defined residual mechanisms
under sample-level response heterogeneity.
2.2. Auxiliary information and known causal structure
Auxiliary-variable methods in nonlinear ICA and identifiable VAEs show
how environment information can break latent symmetries [2, 3]. Kim et
al. [11] further study internal auxiliaries in CRL and use a known causal
graph in auxiliary selection. MICoRe-KG differs by using the graph to define
mechanism residual semantics and using environment variation to align those
residuals rather than to relearn the graph.
2.3. Knowledge-guided causal systems
Recent KBS work demonstrates the growing importance of explicit knowl￾edge in causal learning. Hasan and Gani [13] combine hard and soft prior
constraints for causal discovery. You et al. [12] inject structural causal informa￾tion into a graph-attention representation learner and evaluate interventions
on synthetic and real-world data. Causal-Nest [14] emphasizes practical causal
workflow validation and introduces explicit integrity metrics to detect unre￾liable learned structures. Together these studies support a broader view of
knowledge-based causality: structural knowledge should not merely initialize
4
<PARSED TEXT FOR PAGE: 5 / 24>
a learner; it should be integrated into representation, inference, and validation.
MICoRe-KG contributes at the representation/intervention-localization level.
3. Problem formulation
Let Z = (Z1, . . . , Zd) follow an additive acyclic structural model
Zi = fi(ZPa(i)) + ϵi
, (1)
and let high-dimensional observations satisfy X = g(Z) for an unknown
nonlinear renderer g. In a control environment,
ϵi ∼ P
0
i
. (2)
For sample n in environment u, heterogeneous intervention response is repre￾sented by
ϵni = ϵ
0
ni + SniRni, (3)
where Sni ∈ {0, 1} is sample-specific intervention support and Rni is the
signed effect.
The learner observes (Xn, un) and a supplied graph A, but not Zn, Sn,
Rn, or anchor target identities. A subset Ua of environments forms an anchor
panel. Each anchor has one dominant mechanism and dominant anchor
mechanisms are distinct. This is an identification assumption on the anchor
panel only; non-anchor regimes may revisit mechanisms or affect multiple
mechanisms.
3.1. What is evaluated in the present benchmark
Synthetic CRL evaluations typically resolve latent permutation and com￾ponentwise affine ambiguity before scoring. Our present implementation
performs this evaluation-only alignment before post-hoc mechanism fitting
and CIR scoring. Consequently, the reported AUPRC/IRA values answer the
following diagnostic question:
Does the learned representation contain intervention-localizable
causal information up to the standard synthetic CRL equivalence?
They do not yet constitute an end-to-end target-free deployment eval￾uation. In addition, non-anchor observations participate in unsupervised
representation updates in the current benchmark; therefore the term non￾anchor regime is used instead of unseen environment. A leak-free inductive
protocol is specified in Section 9 as the remaining confirmatory experiment.
5
<PARSED TEXT FOR PAGE: 6 / 24>
High-dimensional X
environment u
Encoder
Zˆ = Eϕ(X)
Graph-defined
residuals ϵˆ
Anchored CIR
γ = P(S = 1 | ϵ, u ˆ )
Anchor shift matrix
maximum-weight matching
supplied causal graph A defines parent sets and residual semantics
Figure 1: MICoRe-KG uses supplied causal knowledge to define mechanism residuals. An￾chor environments align latent coordinates; CIR then produces sample-specific intervention
evidence.
4. MICoRe-KG
4.1. Knowledge-constrained representation
An encoder Eϕ maps observations to Zϕ, and a decoder Dψ reconstructs X.
The supplied graph fixes the admissible parents of each mechanism predictor
ˆfi
. Residuals are
ϵˆi = Zϕ,i − ˆfi(Zϕ,Pa(i)). (4)
Control samples are trained with reconstruction, residual-energy, residual￾covariance, and latent-whitening regularization:
L0 = Lrec + λfE∥ϵˆ∥
2
2 + λindLcov + λwLwhite. (5)
4.2. Anchor residual matching
For anchor environment u and residual mechanism i, we define
Dui =
|µui − µ0i
|
σ0i + η
+ α








log σ
2
ui + η
σ
2
0i + η








. (6)
A maximum-weight bipartite matching on D assigns distinct anchors to
residual mechanisms. The representation is then updated to increase matched
shifts, suppress unmatched shifts, and encourage separation:
LARM = L0 − λsDselected + λnDnonselected + λmLmargin. (7)
Matching and representation updates alternate.
6
<PARSED TEXT FOR PAGE: 7 / 24>
4.3. Causal Intervention Residual mixture
After representation alignment, each environment-mechanism residual is
modeled as
p(ϵi
| u) = (1 − πui)N (µ
0
i
, v0
i
) + πuiN (µ
0
i + δui, v0
i + τ
2
ui). (8)
The control component is anchored to the control residual distribution. The
posterior responsibility
γni = P(Sni = 1 | ϵni, un) (9)
is used as the intervention score. The posterior mean effect is obtained from
the Gaussian additive decomposition. We call the resulting model CIR.
4.4. Intervention-Residual Alignment
MCC evaluates latent correspondence but not mechanism localization.
We therefore define
IRA = 1
|I|
X
n∈I
1

arg max
j
γnj ∈ Tn

, (10)
where Tn is the true intervention-support set and I contains samples with at
least one intervention. IRA is used only when synthetic intervention support
is available.
4.5. Robust residual likelihood and counterfactual operator
An optional R-CIR variant replaces the Gaussian residual likelihood
with Student-t components and robust location/scale estimates when control
residuals are heavy-tailed. As shown later, this provides only a small ranking
benefit and worsens calibration in the current experiment, so it is treated as
an optional robustness diagnostic rather than a core contribution.
Given the posterior mean intervention effect Rbni, a residual-level de￾intervention operator is
ϵ
cf
ni = ˆϵni − Rbni. (11)
A counterfactual latent state is then reconstructed in topological order:
Z
cf
ni = ˆfi

Z
cf
n,Pa(i)

+ ϵ
cf
ni. (12)
7
<PARSED TEXT FOR PAGE: 8 / 24>
5. Theoretical properties
Proposition 1 (support invariance under affine CRL equivalence).. Assume
Zˆ
i = aiZπ(i) + bi with ai ̸= 0 and a consistently transformed structural
mechanism. Then ϵˆi = aiϵπ(i)
. Under Eq. (3), intervention support is there￾fore preserved up to permutation, while numerical intervention strength is
coordinate-scale dependent.
Proposition 2 (unique anchor assignment under separation).. Let d anchor
environments have distinct true mechanisms and let π(u) denote the correct
mechanism for anchor u. If Du,π(u) ≥ Du,j + ∆ for every j ̸= π(u) and some
∆ > 0, then the true anchor permutation is the unique maximum-weight
bipartite assignment.
Proposition 3 (ideal residual de-intervention).. Assume the additive acyclic
SCM is correct and Rbni = SniRni exactly. If the no-intervention counterfactual
shares the same control exogenous noise, then the topological reconstruction
in Eq. (12) exactly recovers the paired no-intervention latent state.
Scope of the propositions.. These results are intentionally conditional. They
do not establish general nonlinear CRL identifiability, calibrated intervention
probabilities, or robustness to misspecified causal graphs.
6. Experimental protocol
6.1. Synthetic benchmark
The publication-scale configuration uses ten predetermined random seeds
(11, 23, 37, 41, 53, 67, 79, 83, 97, and 101) and 1600 samples per environ￾ment. The main nonlinear benchmark has four latent mechanisms rendered
into 16-dimensional observations. Each seed contains a control regime, four
mechanism-diverse anchors, and four non-anchor regimes designed to include
repeated targets, multi-target interventions, lower compliance, and weaker
effects. The supplied graph is fixed for a seed and uses the convention
A[child, parent] = 1.
8
<PARSED TEXT FOR PAGE: 9 / 24>
6.2. Comparators
We compare against VAE [1], iVAE [3], ControlAE, and a residual-surprise
baseline. To isolate representation quality, learned representations are evalu￾ated with the same supplied graph and downstream mechanism/CIR machin￾ery. Oracle-Z+CIR uses true latent states and serves as an upper bound on
the residual-inference stage rather than a deployable baseline.
6.3. Metrics and statistical analysis
The primary endpoint is support AUPRC because intervention sup￾port is sparse. Secondary metrics include non-anchor AUPRC, MCC, IRA,
intervention-strength correlation, environment-level target-set F1, Brier score,
and 15-bin expected calibration error (ECE). For the primary AUPRC end￾point, MICoRe-KG is compared to each learned baseline with a paired one￾sided Wilcoxon signed-rank test across the ten matched seeds. Holm correction
controls the family-wise error rate across the four primary comparisons. We
report mean ± standard deviation and approximate standardized effect size
from the paired-analysis file.
6.4. Research questions
RQ1. Does MICoRe-KG improve intervention localizability relative to matched
learned baselines?
RQ2. How stable is the method across random seeds, and how does anchor
confidence relate to performance?
RQ3. Are CIR scores calibrated, and how do compliance, effect strength,
multiple targets, and sample size affect performance?
RQ4. What do heavy-tail and supplied-graph perturbations reveal about
robustness and failure modes?
RQ5. Which additional results are confirmatory, exploratory, or still pending
under a stricter inductive protocol?
7. Results
7.1. RQ1: ten-seed matched comparison
Table 1 reports the main results. MICoRe-KG has the strongest learned￾representation AUPRC and IRA, while the oracle-Z result shows that CIR is
highly effective when causal coordinates are correct.
9
<PARSED TEXT FOR PAGE: 10 / 24>
Table 1: Ten-seed matched synthetic comparison. Mean ± standard deviation. The current
intervention metrics are computed after evaluation-only affine/permutation alignment of
the learned representation.
Method MCC AUPRC Non-anchor AUPRC IRA Strength corr. ECE
MICoRe-KG 0.811±0.074 0.559±0.210 0.547±0.192 0.602±0.213 0.717±0.161 0.259±0.112
ControlAE 0.714±0.092 0.380±0.096 0.421±0.137 0.363±0.125 0.752±0.132 0.389±0.044
VAE 0.558±0.070 0.405±0.106 0.449±0.128 0.451±0.126 0.703±0.160 0.298±0.035
iVAE 0.460±0.055 0.191±0.006 0.199±0.012 0.249±0.061 0.644±0.183 0.719±0.004
Residual surprise 0.714±0.092 0.375±0.096 0.415±0.133 0.410±0.123 – 0.441±0.009
Oracle-Z+CIR 1.000±0.000 0.990±0.004 0.986±0.006 0.994±0.002 0.971±0.035 0.023±0.012
MICoRe-KG
ControlAE
VAE
iVAE
ResidualSurprise
Oracle-Z+CIR
0.0
0.2
0.4
0.6
0.8
1.0
Support AUPRC
Ten-seed matched comparison
Figure 2: Ten-seed support AUPRC. Error bars show one standard deviation. Oracle￾Z+CIR is an upper bound on the residual-inference stage.
For the primary AUPRC endpoint, MICoRe-KG improves over ControlAE
by 0.178 (9/10 seed wins, approximate standardized effect d = 1.09), over VAE
by 0.153 (9/10 wins, d = 0.92), over iVAE by 0.368 (10/10 wins, d = 2.48),
and over residual surprise by 0.183 (8/10 wins, d = 1.12). The corresponding
Holm-adjusted one-sided p-values are 0.0146, 0.0186, 0.0039, and 0.0146,
respectively. Thus the strongest current evidence is relative intervention
localizability under matched evaluation, not uniformly high absolute accuracy.
The gap between MICoRe-KG and Oracle-Z+CIR is substantial (0.559
versus 0.990 AUPRC), identifying representation quality as the dominant
remaining bottleneck.
10
<PARSED TEXT FOR PAGE: 11 / 24>
11 23 37 41 53 67 79 83 97 101
Random seed
0.0
0.2
0.4
0.6
0.8
1.0
AUPRC
MICoRe-KG seed stability
All regimes
Non-anchor regimes
Mean all-regime AUPRC
Figure 3: Seed-wise MICoRe-KG AUPRC. Non-anchor regimes are shown separately.
7.2. RQ2: seed stability and anchor diagnostics
MICoRe-KG AUPRC ranges from 0.233 to 0.926 across the ten publi￾cation seeds, yielding a wide 95% t-interval for the mean of approximately
[0.408, 0.709]. Figure 3 makes this instability explicit. This variance is not
hidden by reporting only the average.
Anchor assignment accuracy averages 0.925; nine seeds recover all four an￾chor assignments and one seed recovers one of four. The minimum assignment
margin has an exploratory Pearson correlation of approximately r = 0.65 with
AUPRC (p ≈ 0.040), whereas the mean margin and ADI are not significantly
associated with AUPRC. With only ten seeds, this relation is treated as a
diagnostic hypothesis rather than a confirmed predictor of failure.
7.3. RQ3: calibration and intervention-condition sensitivity
MICoRe-KG has lower mean ECE than ControlAE, VAE, iVAE, and
residual surprise, but its ECE of 0.259 ± 0.112 remains too large to describe
the scores as calibrated probabilities. We therefore use the terms CIR posterior
scores or model-based probabilities and reserve a calibration claim for future
held-out calibration experiments.
Across the compliance sweep, mean AUPRC ranges from 0.518 at nominal
compliance 0.2 to 0.596 at compliance 1.0. Effect-strength scaling produces a
relatively flat range from 0.545 to 0.598 AUPRC. An extra multi-target stress
condition yields AUPRC 0.623 ± 0.187 and non-anchor AUPRC 0.683 ± 0.148.
11
<PARSED TEXT FOR PAGE: 12 / 24>
MICoRe-KG
ControlAE
VAE
iVAE
ResidualSurprise
Oracle-Z+CIR
0.0
0.1
0.2
0.3
0.4
0.5
0.6
0.7
0.8
ECE (15 bins; lower is better)
Probability calibration diagnostic
Figure 4: Calibration diagnostic. Lower ECE is better. The oracle result demonstrates
that CIR can be well calibrated when the causal coordinates are correct.
These results indicate that response heterogeneity is not the sole source of
instability.
The sample-size sweep exposes a more important failure mode. Mean
AUPRC is 0.911 at 200 samples/environment and 0.912 at 500, but falls
to 0.710 at 1000 and 0.559 at 1600. Because more data should not be
interpreted as intrinsically harmful, we treat this curve as evidence of sample￾size-dependent optimization/evaluation instability rather than as a scientific
scaling law.
7.4. RQ4: heavy tails and supplied-graph perturbation
Under scaled Student-t control noise with sparse outliers, Gaussian CIR
obtains mean AUPRC 0.666 and adaptive R-CIR obtains 0.681. The paired
difference is small and not significant in a two-sided Wilcoxon test (p ≈ 0.131).
Moreover, Brier score worsens from 0.205 to 0.283 (p ≈ 0.020). R-CIR is
therefore retained only as an optional ranking-robustness extension.
The graph-perturbation experiment must also be interpreted cautiously.
With d = 4, only six lower-triangular edge positions are eligible. Consequently,
requested corruption levels quantize to 0, 1, or 2 actual edge disagreements:
0% and 5% are identical, and 10% and 20% are identical. Mean AUPRC
unexpectedly increases from 0.559 at zero disagreements to 0.628 with one
disagreement and 0.688 with two. This result does not establish robustness
12
<PARSED TEXT FOR PAGE: 13 / 24>
200 400 600 800 1000 1200 1400 1600
Samples per environment
0.0
0.2
0.4
0.6
0.8
1.0
Support AUPRC
Sample-size scaling diagnostic
Figure 5: Non-monotonic sample-size diagnostic. This is reported as a failure mode
requiring a fixed train/validation/test rerun, not as a robustness result.
to graph corruption. It shows that, in the current low-dimensional design, the
supplied graph acts as a strong inductive bias and the coarse perturbation
protocol is insufficient to characterize graceful degradation.
7.5. Exploratory support-size and counterfactual diagnostics
When CIR mixture parameters are estimated from 8, 16, 32, 64, or
128 support samples per non-anchor regime, held-out AUPRC ranges only
from 0.575 to 0.596 on average, with 32 samples giving the highest mean.
Because the representation has already seen non-anchor observations during
unsupervised training, this is a support-size sensitivity study, not evidence of
few-shot adaptation to a genuinely unseen environment.
The counterfactual diagnostic is more promising but also evaluation￾assisted. After synthetic affine alignment and post-hoc mechanism fitting,
the RMSE from the learned latent state to its paired no-intervention latent is
0.458±0.103. Residual effect removal reduces this to 0.194±0.022, a 55.7%±
10.6% mean reduction. Observation-space RMSE falls from 0.0533 ± 0.0064
to 0.0340±0.0036, a 35.7% ±8.6% reduction. These numbers motivate a leak￾free counterfactual rerun but are not presented as an end-to-end deployment
result.
13
<PARSED TEXT FOR PAGE: 14 / 24>
0 1 2
Actual supplied-graph edge disagreements
0.0
0.2
0.4
0.6
0.8
1.0
Support AUPRC
Coarse graph-knowledge perturbation diagnostic
Figure 6: Coarse knowledge-perturbation diagnostic plotted against the actual number of
edge disagreements. The non-monotonic trend motivates a higher-dimensional, replicated
corruption experiment.
8. Claim audit and threats to validity
A central goal of the revision is to make the claim boundary explicit.
Table 2 separates current evidence from exploratory and pending claims.
8.1. Evaluation-only latent alignment
The main synthetic intervention metrics are computed after resolving CRL
equivalence with ground-truth Z. This is appropriate as a representation
diagnostic but can inflate the operational simplicity of downstream residual
inference. The final confirmatory rerun must infer residuals in learned co￾ordinates and use ground truth only to permute predictions at the metric
stage.
8.2. Transductive non-anchor observations
Non-anchor observations participate in unsupervised representation up￾dates. The present paper therefore avoids the phrase unseen environment. A
truly inductive test requires hiding all non-anchor test observations until the
representation is frozen.
14
<PARSED TEXT FOR PAGE: 15 / 24>
Observed latent After residual removal
0.0
0.1
0.2
0.3
0.4
0.5
RMSE to paired no-intervention latent
Oracle-aligned counterfactual diagnostic
Figure 7: Oracle-aligned counterfactual diagnostic. The result is encouraging but remains
exploratory because ground-truth alignment is used before residual inference.
8.3. Low-dimensional knowledge perturbation
The four-node graph makes percentage corruption too coarse. A higher￾dimensional graph with independent corruption replicates, and separate
edge-deletion and false-positive additions, is required before any robustness￾to-misspecification claim.
8.4. Synthetic-only evidence
The ten-seed benchmark is useful for controlled support/strength ground
truth, but it does not replace a real perturbation dataset. Real-data validation
is the largest remaining external-validity requirement.
9. Final confirmatory validation protocol
The algorithmic design is frozen. The remaining experiments should
change the evaluation protocol, not the method. We pre-specify the following
final validation:
1. Generate one causal world per seed and sample independent Dtrain, Dval,
and Dtest from the same mechanisms and renderer.
2. Train the representation only on control and anchor samples from Dtrain.
Non-anchor test observations must never enter encoder optimization.
15
<PARSED TEXT FOR PAGE: 16 / 24>
3. Fit graph-defined residual mechanisms in the learned coordinate system.
Ground-truth Z may be used only after predictions are complete, solely to
resolve permutation/affine equivalence for synthetic scoring.
4. For inductive non-anchor adaptation, fit CIR environment parameters on
k unlabeled support samples and evaluate on disjoint unseen samples.
5. Repeat graph-misspecification experiments on at least d = 8–10 latent
mechanisms, with independent corruption replicates and separate dele￾tion/addition/mixed corruption.
6. Run the Sachs protein-signalling benchmark using a frozen published
pathway graph and a manifest that distinguishes directly evaluable from
ambiguous/unmeasured perturbations.
No additional architecture variant should be introduced after observing
these final test results.
10. Real-world validation protocol
The planned Sachs benchmark [15] is well aligned with MICoRe-KG be￾cause it combines interventional single-cell measurements with a widely used
signalling graph. The primary real-data analysis will treat the measured
proteins as causal coordinates and evaluate residual-based intervention local￾ization under the supplied pathway. A second, semi-synthetic representation
analysis will pass measured protein states through a fixed nonlinear renderer
before applying the representation learner. Intervention conditions whose
chemical target is unmeasured or mechanistically ambiguous will be reported
separately rather than forced into an incorrect measured-node label.
11. Discussion
11.1. Why the KBS framing remains appropriate
MICoRe-KG treats the graph as structured knowledge that defines mech￾anism semantics throughout the pipeline. This differs from graph regu￾larization alone: parent sets determine residual coordinates, anchors align
learned coordinates to those semantics, and CIR converts residual changes
into mechanism-level intervention evidence. The model therefore sits naturally
at the intersection of knowledge engineering, representation learning, and
intelligent causal reasoning, which is consistent with recent KBS work on
knowledge-guided causal systems [13, 14] and causal representations [12].
16
<PARSED TEXT FOR PAGE: 17 / 24>
11.2. What the negative results add
The publication-scale run changes the interpretation of the project in a
useful way. Earlier small-scale experiments suggested near-saturated inter￾vention localization, but the ten-seed study exposes substantial instability.
The oracle result shows that CIR itself is not the main bottleneck; the rep￾resentation is. The sample-size and graph diagnostics further show that
knowledge-guided representation learning can fail in non-obvious ways even
when average metrics improve over standard baselines. Reporting these be￾haviors makes the framework more useful as a research contribution because
it identifies conditions that a practical knowledge-based causal system must
verify rather than assume.
11.3. Limitations
The supplied graph is assumed to be semantically meaningful. The
current benchmark is synthetic, transductive over non-anchor observations,
and evaluation-assisted by latent alignment. CIR probabilities are not yet
well calibrated. Absolute AUPRC varies substantially across seeds. R-CIR
does not deliver a statistically strong improvement and worsens Brier score.
The counterfactual result remains oracle-aligned. The graph-misspecification
experiment is too low-dimensional for percentage-based robustness claims.
Finally, no claim is made that MICoRe-KG solves general nonlinear causal
identifiability or stable causal graph discovery.
12. Conclusion
MICoRe-KG uses supplied causal structure to define residual mechanism
semantics and anchor interventions to align a learned representation with
those semantics. In a ten-seed matched benchmark it improves intervention￾support AUPRC over VAE, iVAE, ControlAE, and residual surprise, with
multiplicity-corrected significance on the primary endpoint. At the same time,
the publication-scale audit reveals substantial seed variance, imperfect calibra￾tion, non-monotonic sample-size behavior, and a graph-perturbation design
that cannot support a robustness claim. The revised paper therefore makes a
narrower but more defensible contribution: knowledge-guided residual align￾ment improves intervention localizability under controlled evaluation, while
the remaining inductive and real-data experiments are explicitly identified.
This claim discipline, together with the final validation protocol, provides a
17
<PARSED TEXT FOR PAGE: 18 / 24>
stronger foundation for a KBS submission than retaining larger but weakly
supported headline numbers.
Data and code availability
The synthetic generator, publication notebook, raw ten-seed results, statis￾tical analysis, robustness diagnostics, and figure-generation tables are included
in the accompanying research package. A permanent public repository and
archival identifier should be inserted before submission. The Sachs benchmark
will use publicly available protein-signalling data with a frozen intervention
manifest.
Funding
Author action required before submission: replace this paragraph
with the verified funding statement. If no specific funding supported the work,
use Elsevier’s no-specific-funding wording.
CRediT authorship contribution statement
Author action required before submission: insert verified CRediT
roles for all human authors.
Declaration of competing interest
The authors declare that they have no known competing financial interests
or personal relationships that could have appeared to influence the work
reported in this paper.
Declaration of AI-assisted technologies
During preparation of this work, the authors used OpenAI ChatGPT
for code scaffolding, experimental organization, literature organization, and
language/manuscript structuring. The authors reviewed and edited the
resulting material, verified the reported analyses and references, and take full
responsibility for the content of the manuscript. This statement should be
edited before submission to reflect the authors’ exact use.
18
<PARSED TEXT FOR PAGE: 19 / 24>
References
[1] D.P. Kingma, M. Welling, Auto-Encoding Variational Bayes, Interna￾tional Conference on Learning Representations, 2014.
[2] A. Hyvärinen, H. Sasaki, R.E. Turner, Nonlinear ICA using auxiliary
variables and generalized contrastive learning, Proceedings of AISTATS,
2019.
[3] I. Khemakhem, D. Kingma, R. Monti, A. Hyvärinen, Variational au￾toencoders and nonlinear ICA: A unifying framework, Proceedings of
AISTATS, 2020, pp. 2207–2217.
[4] B. Schölkopf, F. Locatello, S. Bauer, N.R. Ke, N. Kalchbrenner, A. Goyal,
Y. Bengio, Toward causal representation learning, Proceedings of the
IEEE 109 (5) (2021) 612–634.
[5] K. Ahuja, D. Mahajan, Y. Wang, Y. Bengio, Interventional causal
representation learning, Proceedings of ICML, PMLR 202 (2023) 372–
407.
[6] C. Squires, A. Seigal, S.S. Bhate, C. Uhler, Linear causal disentanglement
via interventions, Proceedings of ICML, PMLR 202 (2023) 32540–32560.
[7] B. Varici, E. Acartürk, K. Shanmugam, A. Tajer, General identifiabil￾ity and achievability for causal representation learning, Proceedings of
AISTATS, PMLR 238 (2024) 2314–2322.
[8] B. Varici, E. Acartürk, K. Shanmugam, A. Tajer, Linear causal repre￾sentation learning from unknown multi-node interventions, Advances in
Neural Information Processing Systems 37 (2024).
[9] B. Varici, E. Acartürk, K. Shanmugam, A. Kumar, A. Tajer, Score￾based causal representation learning: Linear and general transformations,
Journal of Machine Learning Research 26 (112) (2025) 1–90.
[10] I. Ng, S. Xie, X. Dong, P. Spirtes, K. Zhang, Causal representation learn￾ing from general environments under nonparametric mixing, Proceedings
of AISTATS, PMLR 258 (2025) 3700–3708.
[11] K. Kim, H. Nam, I. Hwang, S. Lee, On causal representation learning with
internal auxiliaries, Proceedings of UAI, PMLR 337 (2026) 3061–3082.
19
<PARSED TEXT FOR PAGE: 20 / 24>
[12] D. You, J. Shen, Z. Li, C. Lu, Z. Chen, X. Wu, Causal repre￾sentation learning via graph attention mechanism with aggregating
causal information, Knowledge-Based Systems 334 (2026) 115150.
doi:10.1016/j.knosys.2025.115150.
[13] U. Hasan, M.O. Gani, DKC: Data-driven and knowledge-guided causal
discovery with application to healthcare data, Knowledge-Based Systems
337 (2026) 115384. doi:10.1016/j.knosys.2026.115384.
[14] G.F.V. de Oliveira, F.A. Silva, M.H.S. Mendes, Causal-Nest: A frame￾work for automated causal discovery and inference, Knowledge-Based
Systems 343 (2026) 116005. doi:10.1016/j.knosys.2026.116005.
[15] K. Sachs, O. Perez, D. Pe’er, D.A. Lauffenburger, G.P. Nolan, Causal
protein-signaling networks derived from multiparameter single-cell data,
Science 308 (5721) (2005) 523–529.
20
<PARSED TEXT FOR PAGE: 21 / 24>
Table 2: Claim status after the publication-scale experiment audit.
Status Claim Evidence / restriction
Supported now MICoRe-KG improves interven￾tion localizability over matched
learned baselines
Ten matched seeds; Holm￾adjusted p ≤ 0.019 on pri￾mary AUPRC
Supported now CIR is effective when causal co￾ordinates are correct
Oracle-Z AUPRC 0.990 ±
0.004
Supported now Calibration remains imperfect MICoRe ECE 0.259 ± 0.112
versus oracle 0.023 ± 0.012
Supported now Anchor matching is usually re￾covered
Mean assignment accuracy
0.925; one seed failure
Exploratory Counterfactual de-intervention Large RMSE reduction, but
after synthetic latent align￾ment
Exploratory Support-size adaptation Non-anchor observations
were seen during representa￾tion training
Exploratory Graph robustness Low-dimensional corruption
is quantized and non￾monotonic
Exploratory R-CIR superiority Small AUPRC gain, worse
Brier score
Pending Inductive unseen-environment
generalization
Requires
train/validation/test
separation and no transfer
exposure
Pending Real-data validation Sachs experiment not yet
completed
21
<PARSED TEXT FOR PAGE: 22 / 24>
Supplementary Diagnostics for MICoRe-KG
Agasthya Anirudh Badampudi1∗
1Vellore Institute of Technology, Vellore, Tamil Nadu, India
∗Corresponding author: badampudi.agasthya2023@vitstudent.ac.in
1 Purpose
This supplement records the diagnostics that were intentionally separated from the strongest
manuscript claims after the ten-seed publication-scale audit. Its purpose is reproducibility and
claim discipline rather than adding new headline results.
2 Seed-wise MICoRe-KG results
Seed MCC AUPRC Non-anchor AUPRC IRA ECE
11 .906 .581 .556 .589 .225
23 .914 .926 .877 .926 .106
37 .751 .741 .582 .817 .198
41 .712 .313 .330 .352 .312
53 .793 .483 .504 .583 .238
67 .751 .512 .635 .539 .321
79 .781 .233 .227 .207 .434
83 .787 .447 .410 .607 .407
97 .915 .592 .593 .609 .098
101 .802 .758 .751 .792 .253
The mean AUPRC is 0.559 with standard deviation 0.210. The wide dispersion is a central empirical
limitation and motivates reporting seed-wise values rather than only aggregate bars.
3 Primary paired tests
For the pre-specified primary endpoint, support AUPRC, one-sided paired Wilcoxon tests across
ten matched seeds yield p = 0.004883 versus ControlAE, p = 0.018555 versus VAE, p = 0.000977
versus iVAE, and p = 0.004883 versus residual surprise. Holm-adjusted values are 0.0146, 0.0186,
0.0039, and 0.0146, respectively.
4 Heavy-tailed residual diagnostic
Across ten seeds, Gaussian CIR reaches mean AUPRC 0.666 whereas adaptive R-CIR reaches 0.681.
The paired two-sided Wilcoxon result is not significant (p ≈ 0.131). Mean IRA changes from 0.748
to 0.743. More importantly, Brier score worsens from 0.205 to 0.283 (p ≈ 0.020). R-CIR is therefore
an optional robustness variant, not the default model.
1
<PARSED TEXT FOR PAGE: 23 / 24>
5 Support-size study
Support samples AUPRC AUROC IRA Strength corr.
8 .575 .789 .570 .642
16 .584 .808 .602 .708
32 .596 .829 .621 .724
64 .592 .832 .614 .728
128 .587 .830 .603 .730
Because non-anchor observations were available during unsupervised representation updates, these
values should not be called few-shot adaptation to unseen environments. They measure sensitivity
of post-hoc CIR fitting to support-set size within already observed non-anchor regimes.
6 Sample-size diagnostic
Mean support AUPRC is 0.911 at 200 samples/environment, 0.912 at 500, 0.710 at 1000, and
0.559 at 1600. This non-monotonic pattern should not be interpreted as a statistical learning
curve. It indicates that the current optimization/evaluation stack is sensitive to scale and must be
re-evaluated with independent train/validation/test samples and frozen model-selection rules.
7 Graph-knowledge perturbation diagnostic
With four latent variables, only six lower-triangular edge positions are eligible for flipping. Thus
requested percentages quantize as follows: 0% and 5% produce zero disagreements; 10% and 20%
produce one disagreement; 30% produces two disagreements. Mean AUPRC increases from 0.559
to 0.628 and 0.688 for 0, 1, and 2 disagreements, respectively. This unexpected result invalidates
any claim of monotonic robustness. The final study should use at least 8–10 variables and multiple
independent deletion/addition patterns.
8 Counterfactual diagnostic
After evaluation-only latent alignment, the paired no-intervention latent RMSE falls from 0.458 ±
0.103 to 0.194 ± 0.022 after residual effect removal, a 55.7% ± 10.6% reduction. Observation-space
RMSE falls from 0.0533 ± 0.0064 to 0.0340 ± 0.0036, a 35.7% ± 8.6% reduction. This experiment is
scientifically encouraging but is not a deployment claim because alignment to true synthetic latents
is performed before residual inference.
9 Anchor diagnostics
Mean anchor assignment accuracy is 0.925. Nine seeds recover all four anchor assignments; seed 67
recovers one. The minimum anchor assignment margin has exploratory Pearson correlation r ≈ 0.65
with AUPRC (p ≈ 0.040), whereas ADI and mean margin do not show a significant relation. This
result is hypothesis-generating because n = 10.
2
<PARSED TEXT FOR PAGE: 24 / 24>
10 Exact final validation protocol
The final confirmatory experiment should: (1) generate independent train, validation, and test
samples from the same SCM world; (2) train only on control and anchor training regimes; (3)
infer residuals and CIR scores entirely in learned coordinates; (4) use ground-truth Z only after
predictions are complete, for synthetic metric alignment; (5) expose new regimes only through a
small support set after the encoder is frozen; (6) use a higher-dimensional graph with replicated
deletion/addition corruption; and (7) add Sachs real-data validation. No architecture change should
be made after the final test set is opened.
3

