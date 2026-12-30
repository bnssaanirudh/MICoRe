# Paper 1 operating-point audit — 30 December 2026

Author-review extension under D-081. No training, new data, tuning, threshold selection, primary estimate, or prospective claim. This specification is committed before CI computes tables.

## Report and interpretation
Run `python -m experiments.paper1_operating_points --output <new-directory-outside-repo>`. The source is the exact four archived ZIPs identified by their SHA-256 in the full-evidence manifest. Frozen files stay unchanged.

- A: all observed gate/regime/penalty configurations, including B0, B1, oracle and separately labelled all-event seen-pair variants. Average class-run rates within each 18-class seed, then across 50 held-out development seeds. Do not treat the overlapping training folds as independent model fits.
- B: 80 calibration-grid operating points and 24 selected test outcomes kept in separate tables, with 100 seeds each; the existing interval and test summaries are copied without selecting a test-best threshold. Retrospective, conditional evidence only. Do not use the invalid naive run-binomial p-value.
- C: keep the two historical block profiles separate (the same 20 recordings, not 40 independent observations).
- D: exactly 41 out-of-fold recordings per family/configuration; first sum segment counts within each recording, then average recording-level utility, any-flip harm, correction, flip and override rates. The same aggregation is used for C.
- A/C/D: include all stored settings, not only favourable points. Separate actual window override coverage (accepted / evaluated windows) and disagreement coverage (accepted / all disagreements), with explicit counts and eligibility. The shard-level nominal target and recorded threshold are not actual test coverage; differing eligibility populations are not paired contrasts. Oracles are outcome-dependent references only.
- C/D: matched raw/temperature tests by shard and classifier head report ECE, multiclass Brier and log-loss signed changes (negative = improvement). The notebook uses 15 equal-width top-label confidence bins for ECE; A contains Brier/log-loss and fit time, not ECE or inference latency.
- No new uncertainty calculation is implied by point estimates. B's archived conditional intervals remain separate; historical bootstrap in A/C/D conditions on the fixed predictions. No pooled benchmark ranking, new statistical significance, test-optimal choice, missing-sensor stress results or prospective certificate.

The CI artifact contains aggregate configuration tables, not run-level records, predictions, source data, or a new public dataset mirror. Licence clearance for previously published LiU-ICE derived evidence remains open.

## Gate A/B status cross-check (read-only repository evidence)
At base 02320ecc, the locked split contains 29 distinct Chambers development recordings and 20 disjoint strong test recordings; the phase-3 audit reports 29 development and zero test recordings used. LiU-ICE lists 41 recording IDs across five grouped folds (9/8/8/8/8). The phase-3 counts retain 52 eligible Chambers pairs (minimum 30, HGB gate B recorded passed) and 10 eligible LiU-ICE pairs (exploratory). Chambers counts 10,515 disagreements = 7,341 corrections + 1,370 flips + 1,804 neutral; LiU-ICE 15,173 = 5,040 + 5,941 + 4,192. The existing preflight independently checks the pair support rule (20 events, two recordings) and frozen endpoints. This checks committed aggregates only, not feature-level leakage or independent data access. Latest prior CI commit had five successful jobs including selected raw reproduction with the known nonselected LR warning. Keep task 3.4 and human sign-off open.

## Release status
Pending: full-archive CI execution of the new report; author interpretation and optional manuscript integration. No changes to the existing manuscript, result files, protocol, provider terms or author decisions. Human page review, LiU-ICE permission, outstanding citation checks, declarations, sign-off and DOI remain open.