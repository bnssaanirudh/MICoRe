# Paper 1 — accelerated evidence and editorial plan (29 Dec 2026)

**Target: a bounded 24–48-hour work window, not a submission promise.** Control
Engineering Practice remains the preferred venue, conditional on the evidence
gates and both authors' approval. PR #7 is the review branch; the frozen
protocol, primary results and Study A/B scope are unchanged. This is a
post-result descriptive extension, not a preregistered confirmation.

## What is already verified / what is not

- Study A primary held-out G3 minus G1+ remains a null result: +0.00135,
  interval [-0.00075, +0.00480]. The D-079 development-threshold sensitivity
  changes the operating point and harm headline (6–8/20, vs 4/20 with
  retrospective matched quotas and 11/20 for B1), not the primary result.
  Source: `results/phase6/protocol_sensitivity_chambers.json`.
- D-080 withdraws the old TEP descriptor comparison: the structural block
  was zero; the retrospective seed-level G1+ pass is conditional (5% and
  10%, not 2%). No prospective risk guarantee.
- A–D notebooks are archived (D-071/072; `results/paper1/`). Repeated
  configurations are not independent observations. The compact C/D beta-2
  tables contain 2,560 and 3,476 aggregate rows respectively; the audit
  checks positive denominators, correction/harm/acceptance counts, binary
  harm, utility and override rate against those counts. Classifier raw vs
  temperature calibration improves ECE in 4/16 matched shard/head pairs
  (C, Chambers) and 30/40 (D, LiU-ICE); Brier improves in 4/16 and 30/40,
  log loss in 4/16 and 24/40. These are descriptive configuration counts,
  not significance tests or evidence of gate calibration. Temperature
  scaling is not uniformly helpful.
- Sources: `results/paper1/notebook_{c,d}/run_metrics_beta2.csv` and
  `classifier.csv`. Run `python -m experiments.paper1_fasttrack_preflight`
  twice and compare the JSON receipts; it records SHA-256 of source files.
  This check uses archived aggregates only, not raw data or fits.
- Prior 171 unit tests, evidence verification and the 11-page PDF build
  passed; raw LR scores still differ (D-079; a CI warning since D-084). No
  tolerance was added; raw TEP replay, all-page human visual review, rights and
  both-author approval remain open.

## Work order and acceptance criteria

| Priority | Deliverable | Acceptance criteria |
|---|---|---|
| P0 | Freeze the secondary reporting specification and audit | Archive hashes, same source bytes; deterministic receipt and negative-case tests. No primary re-estimation, threshold selection, or fit. |
| P1 | Risk–utility–coverage and penalty views from existing A–D grids | Inventory available grids, report actual rather than nominal acceptance, by benchmark and classifier family. Show all supported operating points including negative results; distinguish fixed development thresholds, retrospective quotas and test-selected oracle (not deployable). Pair only comparable eligible sets. Aggregate within recording/seed before uncertainty; repeated profiles, splits and heads are not independent. Do not pool benchmarks. B: distinguish calibration operating grid from test-selected summary and its multiplicity adjustments; no selecting a test-optimal threshold. |
| P2 | Calibration and robustness audit | Export raw/temperature ECE, Brier, log loss by matched shard/head; show improvements and deterioration with denominators. Check notebook definitions and binning before interpretation. A archive classifier metrics include Brier/log loss and fit time, not ECE or inference time; no reliability curve from aggregates alone. Inventory non-selected family, native LiU-ICE metrics and other D-080 omissions; report unavailable analyses explicitly. |
| P3 | Conditional deployment realism | Only if exact model/raw-input recovery and provenance, rights, frozen perturbation protocol, and leakage guards are approved: CPU-only sensor degradation/missing-channel checks and latency measurement. Specify hardware, batch size, warm-up and timing quantiles. No new head training on held-out pairs, no post-hoc tuning, no deadline-driven synthetic evidence. Otherwise defer these tests and retain limitations. |
| P4 | Editorial cross-review | Rebuild the actual CEP package; inspect every page, tables, figures, claims, citations and rights; reconcile supplements and README; preserve discrepancy receipt and explicit scope. Both authors approve before merging or submitting. |

P1–P2 are the immediate high-value archive-only work; full archives contain
more than the compact tables, so inspect manifests before determining which
curves can be reconstructed. Prediction-level arrays or saved model weights
are not present in the compact tables; do not manufacture reliability
diagrams, latency or perturbation results from classification summaries.
Fresh independent prospective seeds, physical validation and Paper 2 AMD
are outside the fast-track scope.

## Proposed coordination (not fixed assignments)

- Anirudh: evidence inventory, deterministic tables/figures, provenance and
  editorial integration; check scope for optional CPU replay.
- Akshat: review estimands, paired unit/coverage rules and D-080 omissions;
  confirm source/licence facts (including contacting LiU-ICE organisers
  about derived-data redistribution); cross-check interpretations and paper.
- Both: review each other's outputs, retain the null and negative results,
  and agree on the decision to stop or proceed. No merging or submission
  until agreed. If the work window is insufficient, finish P0–P2 and report
  remaining limitations rather than inventing evidence.
