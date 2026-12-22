# V8 acquisition implementation plan

Started 12 December 2026 at Anirudh's request to implement the supplied team idea packet. This is a new workstream; the completed fixed-sensor study, its results and its protocol remain intact. The working paper framing in EXT-045 is unchanged. The packet's architecture is now an implementation objective, not a claim of completed experiments.

## Milestones and acceptance criteria

| Task | Work and dependencies | Deliverable / exit condition |
|---|---|---|
| 10.1 | Freeze the smallest software contract and engineering-only protocol | Immutable policy observations; labels separate; explicit acquisition cost units, reset and missingness semantics; no confirmatory performance claim. |
| 10.2 | Implement replay, fixed-order and seeded-random policies; development-only smoke | Tests reject future/hidden reads, overspending and malformed inputs; repeated queries do not charge twice; resets reproduce the same trace. Run on a manifest-verified published development recording, without fitting or tuning. |
| 10.3 | TEP source/data readiness and new split register | Obtain and verify raw/converted TEP; reconcile onset, columns, fault exclusions and seeded-run identities against primary sources. Enumerate every run previously used in D-043/D-044. Commit the extension's split IDs/hashes before fitting. Keep reused recordings exploratory. |
| 10.4 | Small end-to-end classification baseline | Train-only preprocessing; CPU HGB/logistic baseline; masked-input model and simple temporal comparator on TEP; macro-F1, per-class confusion and runtime. No all-sensor upper-bound assumption. Freeze model selection on development only. |
| 10.5 | Budgeted acquisition pilot (packet E04/E05) | Same evidence, query costs and budgets for random, fixed, entropy and structural-greedy policies. Compare cost/accuracy and isolation delay on independent runs. Document source of fault signatures and conditional distributions; do not invent TEP physics. |
| 10.6 | Revision metrics and episode calibration (E06) | Retain/revise/defer trace; corrections, harmful/neutral revisions, missed corrections, coverage and conditional denominators. Commit the policy family and target before independent calibration. Justify representative independent episodes and class mixture; report failure to certify. |
| 10.7 | Predictive/graph ablations (E02/E03/E09) | Persistence and linear predictor, then compact GRU/TCN; physical graph versus no/random graph. Add prediction to acquisition only after a matched-cost improvement. Keep imputation distinct from forecasting and actual observations. |
| 10.8 | Robustness and external evidence (E07/E08/E12) | Frozen outages/noise/delay schedules and regime splits; paired run-level inference. LiU-ICE exploratory with enough independent groups; do not transfer TEP risk guarantees to it. |
| 10.9 | Replay demo and reproducible package (E11) | Streamlit interface over the tested replay API: actual observations, masks, costs, hypotheses, retain/revise/defer log and offline metrics. CPU start-up, reset and failure behavior tested; no operational control. |
| 10.10 | Optional action-conditioned extension (E10) | Separate validated simulator and intervention protocol; held-out action rollouts versus simple dynamics. Start only if the acquisition pilot and data sources justify the extra scope. |

Stages 10.1–10.2 start now. Stages 10.3–10.6 form the first research milestone; 10.7–10.9 follow the evidence. These are dependency milestones, not promises that unmeasured models can be completed on fixed dates. The two members can pick the next unblocked task; neither is credited for review or work not performed.

## Evaluation separation

The old Chambers test set and TEP calibration/test runs have already been analysed. They may illustrate software behavior but cannot be renamed fresh confirmation. For the extension, candidate unused TEP runs must first be checked for prior use and duplication across releases/run IDs; commit an explicit disjoint train/development/calibration/test register before any new model fit. Until that register is frozen, work is engineering or exploratory development only. The first smoke reads a locked Chambers development recording only.

The research protocol will specify the initial sensor set, channel/cost groups, decision horizon, budget grid, eligible actions, classes/onset handling, independent unit, tuning budgets, primary comparison, effect threshold, uncertainty and multiplicity rules. None is selected by looking at a new test result. Calibration is of a stated episode-risk target; it is not automatically risk conditional on accepting a revision or a guarantee under arbitrary drift.

## Compute and artefacts

Begin with the existing Python package and CPU tests. TEP reruns require its ignored raw files and R conversion from the README. No paid GPU or cloud purchase is assumed. A small GPU model is an optional later dependency after the CPU pipeline is validated.

New implementation lives in `src/micore_fuse/acquisition/`; experiment entry points call existing provenance verification and additionally record the extension-protocol/config hashes. Outputs go to `results/acquisition/` and are explicitly marked engineering/development/confirmation. New code and each result update tasklist and decisions together. The existing `docs/protocol.md`, historical directory and frozen experimental outputs are not rewritten.
