# Paper framing decision — 12 December 2026

Status: Anirudh selected **near-null plus a separate TEP certificate study** in the working session on 12 December. This is the working writing direction; Akshat's acknowledgement is still required to close team task 6.10. It implements D-040 and D-044 without changing an endpoint.

Suggested title: **When Should Added Sensors Change a Diagnosis? A Protocol-Specified Audit of Transfer Gates and Run-Level Harm Control**

## Claims and evidence

| Finding | Evidence | Permitted interpretation |
|---|---|---|
| Physics-informed transfer did not demonstrate superiority | `results/phase6/test_chambers_heldout.json`, D-036: G3 − G1+ +0.0014, 95% CI [−0.0008, +0.0048] | Main result is near-null; absence of significance does not establish equivalence or that physics never helps. |
| Structural placebo finding is suggestive | Same file: G3 − G3πI +0.0025 [−0.0004, +0.0066]; Holm p 0.163; 0/25 shuffles reach G3 | Descriptive finding. The shuffle count is not a replacement for the clustered inferential test. |
| Statistical descriptor block fails its placebo | Same file: G3 − G3πD −0.0018 [−0.0042, −0.0001], Holm p 0.037 | Report the adverse contrast; do not silently drop the block and rename a post hoc winner. |
| Simpler rules remain strong | Same file: G3 − B3 −0.0073 [−0.0182, −0.0005] | No claim that G3 is the best diagnostic gate. |
| Gating reduces empirical harm on Chambers | `results/phase6/harm_chambers.json`, D-042: any-flip recordings 11/20 for always-fuse, 4/20 for B3, G1+ and G3 | Descriptive, defined after the main results; no physical safety certificate and no physics attribution. |
| Learning-curve hypothesis unsupported | `results/phase6/learning_curve_chambers.json`, D-040: H2 +0.0060 [−0.0032, +0.0194] | Directional pattern, not confirmation of the theory. |
| TEP descriptor contrast is exactly zero | `results/tep/test.json`, D-044: G2 and G1+ accept identical events | No incremental benefit in this implemented setting; not universal equivalence of model classes. |

## Separate TEP risk study

TEP was added after the physical benchmark results, through Amendment 10 before its signals were read. It is a published **simulator dataset**, not plant measurements and not a confirmatory replication of the original physics hypothesis. Its gates have no structural descriptor block.

Calibration uses 1,800 runs, test uses another 1,800. Report the existing fixed-sequence Learn-then-Test procedure, its target population, the independent-run and calibration/test distribution assumptions, and δ = 0.10. δ is the calibration failure probability under the assumptions, not a tolerated harm rate. The fixed balanced fault-class allocation also needs an explicit justification for the pooled binomial test before a formal guarantee is asserted in the manuscript; independent runs alone do not establish identical Bernoulli probabilities.

| Nominal run-harm target α | Selected development quantile-grid position | Harmful test runs | Test proportion | Exact 95% interval |
|---|---|---|---|---|
| 0.10 | 55% | 159/1800 | 8.83% | [7.56%, 10.24%] |
| 0.05 | 30% | 72/1800 | 4.00% | [3.14%, 5.01%] |
| 0.02 | 15% | 38/1800 | 2.11% | [1.50%, 2.89%] |

Source: `results/tep/test.json`, `ltt.gates.G2`; G1+ gives identical results. The grid positions are labels derived from development score quantiles, not measured test acceptance rates.

The 2% point estimate exceeds its target. Finite test-sample fluctuation is possible even with a valid population bound; these observations neither prove nor disprove calibration validity. Do not write that every target “held on test.” No guarantee transfers to shifted conditions, LiU-ICE, or arbitrary deployment fault prevalences. Run loss and run harm are different: the existing run-loss certificate permits always-fuse at the looser targets despite negative utility (D-044). The near-zero placebo p-value on TEP is a floating-point artefact, not a discovery.

## Draft result paragraph

In a protocol-specified evaluation on held-out disagreement pairs, the physics-informed transfer gate did not demonstrate an improvement over its frozen non-physical comparator. A structural-descriptor placebo suggested a small descriptive signal, while the statistical descriptor block did not improve decisions. Simple gating reduced empirical harmful revisions relative to always accepting the added sensors. A separately added Tennessee Eastman study produced identical decisions for descriptor and comparator gates and calibrated run-harm thresholds on independent simulation runs. These results support reporting diagnostic revision risk explicitly, while providing no demonstrated superiority of the proposed physics-informed gate.

## Writing boundaries

Keep the dated protocol amendments and the corrected seen-pair/held-out estimand history visible. Use “protocol-specified” or explain the time-stamped repository record rather than imply an external trial registration. Synthetic studies remain internal checks (D-042). No GNN, world model, active acquisition, defer policy, unknown-fault recognition, or deployment novelty is claimed. Journal submission remains conditional on gate E and the outstanding source and certificate-assumption checks.
