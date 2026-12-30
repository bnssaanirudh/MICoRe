# MICoRe-FUSE — TARP technical report (author review)

**Team:** Badampudi Agasthya Anirudh (23MID0054), Akshat Agrawal (23MIC0079).
**Institution:** VIT Vellore. **Status:** author-review draft, 20 December 2026; updated 23 December 2026 (D-063, D-064).
Guide, format and final review date remain to be confirmed.

## Problem and method
An added sensor can fix an incumbent fault diagnosis or overturn a correct one.
The completed fixed-sensor study tests whether physics-informed disagreement
gates improve the decision. The protocol, frozen in the repository before testing, fixes
held-out recording/pair splits, features, utility and comparator selection.
The new acquisition workstream uses causal replay, explicit masks, finite query
budgets and separate truth-based revision evaluation. That workstream is not
yet a validated industrial method.

## Study A: frozen fixed-sensor results
On 20 withheld Causal Chambers recordings, G3 minus G1+ is 0.00135
(95% interval -0.00075 to 0.0048); superiority and learning-curve hypotheses
are unsupported. Always-fuse has an accepted harmful flip on 11/20 recordings,
compared with 4/20 for B3, G1+ and G3. This is empirical harm, not proof of
physical safety or a unique G3 advantage. Always-fuse has the highest mean
held-out utility (0.1842, against 0.1786 for B3 and 0.1713 for G3), so gating
buys fewer harmed recordings at a utility cost. That holds at a matched override
rate; with thresholds fixed on development data the gates harm 6–8/20 recordings
and have higher utility than always-fuse (post hoc check, D-079). The LiU-ICE relative
shift tolerance is met when the test batch is ranked, but not with thresholds
fixed on development data (D-083), and absolute utility deteriorates. Source:
`results/phase6/test_chambers_heldout.json`, `harm_chambers.json`, `h5_liuice.json`, `protocol_completion.json`.

## Study B: independently grouped TEP analysis
The original 1,800-run certificate is superseded because fault classes share
simulation seeds. Amendment 11 uses 100 calibration and 100 test seeds.
The 10% target permits the 30% development-grid operating point (mean test
seed harm 4.0%); the 5% target permits 15% (2.11% harm). No level
passes at 2%. These passes are retrospective and conditional. The TEP descriptor
comparison is withdrawn (D-080). Source: `results/tep/seed_ltt.json`. Claims are restricted
to the defined balanced target population and assumptions.

## Study C: separate AMD extension
The frozen V6 compact record contains 1,513 exploratory jobs, 360 protected
evaluations and 18,000 numeric-group records. Equal-condition accuracy is
47.25% clean-trained, 76.49% drift-trained and 77.19% routed. These are
distinct study endpoints; routing does not improve every condition, and the
graph advantage and unified certificate are unsupported. Hydraulic condition
overlap and lack of independent external testing remain limitations. Source:
`research/amd_2026_12/docs/CLAIMS.md`, preserved archive and tables.

## Engineering demonstration and remaining work
The separate extension integration includes masked baseline training,
budget-matched policies, seed-group risk-calibration logic, graph/forecast
fixture checks and an interactive workbench. These deterministic generated
fixtures are software checks only and excluded from the scientific evidence.
The previously proposed acquisition split overlaps AMD protected IDs; no new
real-cohort model training, independent confirmation or new risk certificate
is authorised until the cohort is qualified and protocol frozen.

## Reproduction and submission
The public evidence verifier regenerates archived contrasts; the private FAST
and Dense V2 archive integrity has been verified without publishing weights or
traces. Later complete weights/traces remain unlocated. Re-audit on 23 December (D-064): a clean clone passes 162/162 tests and every
re-run result, including the primary held-out run, reproduces the committed
file exactly. The workbench shows incumbent and fused labels, descriptors and
gate decisions on development data. Independent training
replication, competition harness qualification, full citation-to-claim review,
licensed data access and both authors' declarations are open.
The journal candidate (Paper 1, Studies A and B only, D-063) is retained in
author-review status, not submitted; Study C and the acquisition extension
are future work.
