# Notebook A: grouped retrospective TEP sensitivity (28 December 2026)

Anirudh supplied `c59821328a0073b9_evidence.zip` from the real-data paper-mode Notebook A execution. Archive SHA-256: `853d9b877a35763577f7652e8440ab4e2b0d650811befc748cd98e8864583600`. The original archive remains in private project evidence storage; this commit includes the exact aggregate tables, split plan, provenance, and integrity manifest in [results/paper1/tep_grouped_notebook_a](../results/paper1/tep_grouped_notebook_a). No raw signals, cache, binary archive or earlier synthetic smoke evidence are committed.

## Scope and audit

- 20/20 completed shards (5 outer seed-group folds × LR, HGB, extra trees, random forest); 50 historical TEP training seeds, 18 classes, 84,750 held-out windows per classifier family; 558,000 policy/run metric rows (not independent observations).
- Each outer fold uses disjoint groups for classifier fit (22), gate fit (10), threshold (8), and out-of-fold evaluation (10). Each of the 50 seeds serves as evaluation once per family. Fifty distinct exact within-seed prefixes; no detected inter-seed prefix collisions. This does not establish independence.
- ZIP CRC, all 92 manifest hashes, every shard's individual file hashes and all metric-row utility identities passed. Re-run the audit with `python experiments/verify_paper1_notebook_a.py c59821328a0073b9_evidence.zip`. This is an artifact audit, not independent model training or raw-source verification.
- Notebook provenance names base commit `734fab3d6217474acf4986a28c8f6633ada71648` and records a notebook code identifier, software versions and pinned raw-file manifest. The executing notebook was external to Git; its code identifier is not a Git commit. Preserve the exact source before claiming independent reproduction.
- This uses already opened development seeds; not the original independent Study B evaluation or a new prospective cohort. Overlapping training partitions mean conditional bootstrap intervals are not procedure-level independent-validation inference. TEP has no structural descriptor in this experiment.

## Classifier accuracy (mean across five folds)

| Family | S | S+G | Difference (percentage points) |
|---|---:|---:|---:|
| LR | 92.214% | 92.566% | +0.352 |
| HGB | 96.677% | 96.807% | +0.130 |
| ET | 94.606% | 94.457% | -0.149 |
| RF | 94.995% | 95.025% | +0.030 |

## Descriptive comparison with B3

The notebook's own declared primary contrast is G2S minus G1+ (second table), not this one.

At beta=2, development-B3-optimal nominal coverage, G2S minus B3 (utility fractions expressed as percentage points; paired seed-bootstrap conditional 95% intervals):

| Family | Difference | Interval |
|---|---:|---:|
| ET | +0.08267 | [0.04499, 0.12179] |
| HGB | -0.06222 | [-0.11465, -0.01976] |
| LR | +0.01979 | [-0.04751, 0.08666] |
| RF | -0.00156 | [-0.05262, 0.04834] |

Declared primary contrast, G2S minus G1+, same units and operating point:

| Family | Difference | Interval |
|---|---:|---:|
| ET | +0.0071 | [-0.0024, 0.0177] |
| HGB | +0.0061 | [-0.0055, 0.0180] |
| LR | +0.0040 | [-0.0181, 0.0251] |
| RF | -0.0173 | [-0.0336, -0.0013] |

G2S versus G1+ intervals straddle zero for ET, HGB and LR; RF is negative. The descriptor does not demonstrate consistent incremental benefit. Realized coverage differs even at matched nominal targets; report it, not exact matching. No multiplicity-adjusted claim is made. Report classifier dependence and negative results; do not select a winner after opening the data or modify the frozen primary estimand.

## Next

Notebook B risk calibration, C Chambers and D LiU-ICE evidence pending; independent confirmation, corresponding author details and all-author approval remain open. AMD sequential results remain separate for Paper 2.
