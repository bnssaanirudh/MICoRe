# Paper 1 — second, adversarial review (28 December 2026)

Scope: re-evaluate the first preflight (D-067 and D-068) against the
producing algorithms, protocol and frozen aggregates. First preflight
claims are narrowed below. No new raw data opened or model fitted.

## Findings and claim ledger

| Claim | Evidence / implementation | Disposition |
| --- | --- | --- |
| Study A is a fully nested unseen-pair comparison | phase5_development.py selects penalties using pooled held-out development pair-fold loss; phase6_heldout.py uses those selected penalties and excludes a pair's fold from the corresponding final gate fit; phase6_test.py fits the statistical table from all development labels | Narrow: held-out to gate fit, not all selection decisions. Baseline classifiers and descriptors legitimately have development class information; no evidence here of test-label tuning. |
| All-fusion comparator | phase6_test.py build selects only development-eligible pairs; phase6_heldout.py B1 is ones on sel; 6,060 scored disagreements and 20,000 total rows | B1 is fusion of every scored disagreement, not unconditional fusion across all rows/pairs. Other disagreements are not overridden in the reported estimand. |
| Study A implements test support floor | phase6_test.py build selects eligible development keys only; phase6_heldout.py never checks 10 events / 2 recordings | Actual primary evaluation omitted specified test floor. Report implementation discrepancy, do not silently apply floor after seeing outcomes. Cannot tell impact from aggregates. |
| Study A CIs establish generalisation of online gates | stats.py resamples completed per-recording utilities conditional on a shared global retrospective ranking; it never reranks | Descriptive conditional uncertainty; not online threshold-transfer or new-batch procedure-level inference. |
| B3 vs G3 | Frozen utility 0.17860 vs 0.17130 at beta=2 | Retain observed ordering, conditional interval only. |
| Study A harm | harm_chambers.json and held-out gate counts, B1 11/20 vs B3/G1+/G3 4/20 | Scored disagreement subset and fixed allocations; do not describe as a plant-safety effect. |
| Study B development folds independent by seed | pipeline.tep_folds shuffles within each class, not by seed. Reconstructed seed assignments: 45/50 groups span five folds, 5/50 span four | Development validation may be optimistic; not proof of train/test cross-file leakage. No group-aware retraining in this review. |
| TEP G2 statistical descriptor | Historical SPEC and the zero structural block confirmed in D-067 | Withdraw intended comparison and placebo, keep archived outputs. |
| TEP risk is prospectively certified | Amendment 11 recorded after earlier calibration/test cohorts opened; seed audit establishes within-index dependence, not cross-file independence | Retrospective conditional pass. Mathematical fixed-sequence result for ex ante fixed gate/grid under independent sampling is valid in principle; prospective empirical certificate not established. |
| TEP eligibility share is exact acceptance | tep_seed_ltt.py stores nominal quantiles, threshold ties possible and pair eligibility applies | Nominal development share only, not actual test acceptance. |
| TEP run-harm target 2% fails due to observed losses | Minimum implemented HB p-value with n=100 even at zero mean loss is .98^100=.13261956 | With this particular test, 2% target impossible at n=100, even at zero loss. Minimum 114 independent zero-loss groups for delta=.10. Not a guarantee of adequacy for positive loss. |
| LiU-ICE and TEP windows establish onset detection | data/liuice.py and data/tep.py use annotated onset to label and exclude transition windows | Retrospective classification, not blind detection onset or full operational stream. |

## New read-only checks

Run `python experiments/paper1_second_review.py` (PASS). Utility
arithmetic checked at beta 1, 2, 5 for B1/B3/G1+/G3, using only frozen
counts and the 20,000-row denominator. At beta 5, B3 U=.15725,
G3=.12695, G1+=.12385, B1=.10185; B3 accepts 66 flips vs B1 549.
This sensitivity was in the frozen protocol. No tuning or new claims
of significance. Post hoc fixed-allocation deletion diagnostic:
G3-G1+ positive in 2, negative in 4, tied in 14 recordings; range
of leave-one-recording-out means [-.00015789,.00168421]. G3-B3
range [-.00789474,-.00268421]. Reranking is not performed, hence
these are influence summaries of recorded allocations only.
Exploratory multiplicity sensitivity from existing calibration p-values:
with delta/3 the first two target quantile shares would be 25% and 10%;
2% still fails. This is not a new registered analysis or test result,
and no test metrics are estimated for these alternative thresholds.

## Citation-to-claim checks (additional, not a full literature audit)

- Learn-then-Test published metadata and framework confirmed:
  https://doi.org/10.1214/24-AOAS1998; distinguish fixed-sequence
  assumptions from historical retrospective reanalysis. The precise
  conservative p-value calculation was checked against implemented code
  and frozen results, not claimed to be verbatim the source's formula.
- Causal Chambers publisher record confirms title/authors/volume/pages:
  https://doi.org/10.1038/s42256-024-00964-x.
- LiU-ICE organizer explicitly requests Jung et al. citation for research:
  https://vehsys.gitlab-pages.liu.se/diagnostic_competition/en/index_competition_24.html
  and https://arxiv.org/abs/2408.13269. Redistribution permission not established.
- Chiang & Braatz original PDF explicitly discusses excluding faults 3, 9, 15:
  https://web.mit.edu/braatzgroup/54_Process_monitoring_using_causal_map_and_multivariate_statistics_fault_detection_and_identification.pdf
  use cautious wording "previously reported difficult to diagnose."
- Träuble et al. https://arxiv.org/abs/2107.01057, Lai et al.
  https://aclanthology.org/2023.findings-eacl.74/, and Jitkrittum et al.
  https://arxiv.org/abs/2307.02764 support negative flips, gated updates
  and the limits of confidence-based deferral respectively.
- Coursey et al. https://doi.org/10.4230/OASIcs.DX.2025.15 supports use of
  neural estimators guided by structural analysis; dropped unnecessary
  claim of winning, not verified in cited article by this review.
- Aryal et al. https://doi.org/10.1088/1361-6501/ae739a publisher record
  confirms correlation-based graph work and volume 37/article 235109;
  removed unverified issue number.
- Jung et al. https://doi.org/10.1016/j.conengprac.2018.08.013
  supports combination of model-based diagnosis and learned classifiers.
- Remaining references and exact TEP dataset licence/sampling provenance
  require final primary-source cross-check. Dataset DOI could not be
  opened via web retrieval in this session.

## Recommended next experiment (not approved/frozen)

1. Inventory all development/test seed IDs and AMD-used/reserved IDs,
   and compare all pre-fault prefixes across source files; prefix
   uniqueness is not itself proof of independence. Obtain generation
   provenance or an independently generated/published cohort. Do not
   assume a numerical index not seen in Paper 1 is fresh across projects.
2. Freeze a new protocol on a separate review branch before any new
   signal/outcome access. Fix the scientific question, primary gate,
   train/calibration/test independent seed groups, exact harm functional,
   eligibility, thresholds, tie rule, multiplicity and sample planning.
   Minimum 114 independent calibration groups only for the 2% zero-loss
   case at delta=.10; plan larger with nonzero expected harm. Do not use
   the old test cohort as a new prospective test.
3. Use grouped-by-seed development folds and correct G2S mapping in the
   new experiment only; independently review every gate and score path.
   Fixed thresholds, no batch rank, no test-only eligibility floors.
4. Evaluate once on genuinely fresh test groups; report realised harm,
   utility, actual override coverage, seed-bootstrap uncertainty and
   calibration set size. Keep Paper 2 untouched.
5. If genuinely fresh independent groups are unavailable under the
   published-data-only project constraint, retain the current paper as a
   transparent retrospective empirical audit and do not claim prospective
   safety certification. Confirm scope with both authors before submission.

The local environment cannot compile the actual Elsevier class (not
installed and TeX format unavailable). Static checks and vector output
are not a substitute for a real final build. No raw data available in
this scratch snapshot; no independent raw integrity check or full training
rerun was conducted. Prior D-064/D-065 reproductions are historical.
