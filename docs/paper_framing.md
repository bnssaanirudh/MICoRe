# Paper framing decision — 12 December 2026

Status: **approved by both members.** Scope (D-063): Paper 1 contains Study A and Study B only; the CEP candidate in `research/amd_2026_12/submission/cep/` implements this framing. Anirudh selected near-null plus a separate TEP study on 12 December; Akshat approved it on 22 December (D-062), closing task 6.10. It implements D-040 and D-051 without changing an endpoint.

Suggested title: **When Should Added Sensors Change a Diagnosis? A Protocol-Specified Audit of Transfer Gates and Seed-Level Harm Control**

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

Amendment 11 supersedes the run-level analysis: there are 100 calibration and 100 test seeds, each shared by 18 class runs. The estimand is mean per-seed fraction of class runs with a negative flip. The fixed-sequence Hoeffding–Bentkus analysis uses delta = 0.10. The formal statement is conditional on independent representative seeds and the frozen target population.

| Target alpha | Eligible development-grid share | Test mean seed harm | 95% seed-bootstrap interval |
|---|---|---|---|
| 0.10 | 30% | 4.00% | 2.5–6.4% |
| 0.05 | 15% | 2.11% | 0.8–4.4% |
| 0.02 | none certified | — | — |

Source: `results/tep/seed_ltt.json` (D-050/D-051). Both gates give identical results; no transfer to the AMD joint policy, physical deployment, or arbitrary prevalence is claimed. The old run-level numbers remain descriptive history only. The AMD sequential study is not part of this paper (D-063); it is future work for a separate paper.

## Draft result paragraph

In a protocol-specified evaluation on held-out disagreement pairs, the physics-informed transfer gate did not demonstrate an improvement over its frozen non-physical comparator. A structural-descriptor placebo suggested a small descriptive signal, while the statistical descriptor block did not improve decisions. Simple gating reduced empirical harmful revisions relative to always accepting the added sensors. A separately added Tennessee Eastman study produced identical decisions for descriptor and comparator gates and calibrated run-harm thresholds over independent simulator seeds. These results support reporting diagnostic revision risk explicitly, while providing no demonstrated superiority of the proposed physics-informed gate.

## Writing boundaries

Keep the dated protocol amendments and the corrected seen-pair/held-out estimand history visible. Use “protocol-specified” or explain the time-stamped repository record rather than imply an external trial registration. Synthetic studies remain internal checks (D-042). No GNN, world model, active acquisition, defer policy, unknown-fault recognition, or deployment novelty is claimed. Journal submission remains conditional on gate E and the outstanding source, private backup and coauthor approvals.
