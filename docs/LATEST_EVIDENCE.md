# Latest evidence ledger

Prepared 3 December 2026 from recovered source packages. The V4A and V4B ZIP files dated 27 November are the newest executed campaigns recovered. Historical V3 and KG records describe different protocols and should not be pooled with V4.

## V4A synthetic campaign

Sources: `experiments/v4a/analysis.json`, `status.json`, `plan.json`, `summary.csv`, `evidence_gate.json`, and `units/*/{result.json,predictions.npz,worker.log}`.

| Quantity | Saved value |
|---|---:|
| Planned/completed campaign units | 290/290 |
| Primary worlds | 32 |
| V4_sparse mean AP | 0.9318434265 |
| Joint matched filter | 0.9209456925 |
| Diagonal sparse | 0.8647456679 |
| Graph-free sparse | 0.8338398475 |
| Graph-robust lower score | 0.9301784421 |
| Mixture diagnostic | 0.9277212859 |
| V3-inspired residual | 0.8442978060 |
| HGB | 0.7214082247 |
| Weak logistic | 0.5681236785 |
| Source 0 | 0.7699141102 |
| Source 1 | 0.7376863883 |

The saved paired mean AP delta against the joint matched filter is **0.0108977340**, with world-bootstrap 95% interval **[0.0092396056, 0.0124679866]**. Against diagonal sparse recovery, the delta is **0.0670977586**, interval **[0.0640174576, 0.0702326347]**. These establish a positive result under this synthetic protocol if the archived artifacts and evaluation are valid. They do not settle physical transfer, identifiability, novelty, or whether every comparison is equally informative under a different supervision budget.

The archive labels primary confirmation complete, but its evidence gate explicitly disallows paper claims pending independent review, the original V3 artifact, valid physical benchmarking, mathematical proofs, and novelty review. Preserve these conditions when writing the paper.

## V4B physical/external campaign

Sources: `experiments/v4b/physical/chamber_pilot/result.json`, `split_audit.json`, `predictions.npz`, paired feature receipts, and `evidence_gate.json`.

| Method | Target AP | Top-1 on intervention |
|---|---:|---:|
| Full covariance template | 0.4659326509 | 0.5408333333 |
| Diagonal template | 0.3573165257 | 0.4616666667 |
| Sensor-only logistic | 0.4038976557 | 0.4408333333 |
| Sensor-only HGB | 0.3986859350 | 0.4050000000 |
| Image/second-source logistic | 0.6347578319 | 0.5741666667 |
| Image/second-source HGB | 0.6070644952 | 0.5591666667 |
| Early-fusion logistic | 0.6531903018 | 0.5908333333 |
| Early-fusion HGB | 0.6291800550 | 0.5766666667 |
| Late-fusion logistic | 0.6099401827 | 0.5675000000 |

All rows use 1,440 test samples. The covariance template trails early-fusion logistic by **0.1872576510 AP**, about 18.73 percentage points.

The split audit says: one documented experiment per regime, first 60% for training, final 20% for testing, and a middle 20% gap. This is a within-experiment temporal pilot. **Independent-run validation is false.** The endpoint is assigned condition/fault target ranking; it is not individual compliance or causal graph inference.

The external campaign has zero verified worlds out of twelve expected. PRONTO is blocked because verified episode labels and a synchronized paired-view manifest were not supplied. Its inventory/template is preparation evidence, not a scored benchmark.

## Earlier evidence

- The prototype joint-versus-independent AP difference was only 0.0007, with joint AUROC slightly lower.
- V3 N11 reported a 0.0052 mean AP advantage over weak logistic with a confidence interval crossing zero.
- V3 covariance-feature ablations did not isolate a covariance-specific improvement.
- Missing graph edges produced downstream attribution errors. Historical control shift raised false alarms from 9.8% to 30.4%.
- KG ten-seed manuscript aggregates were internally consistent but complete original per-method prediction/checkpoint evidence was missing in the historical audit. Do not reclassify those aggregates as rerun V4 evidence.

## Claims currently supported and open

| Claim | Status |
|---|---|
| A substantial synthetic experimental pipeline exists | Recovered code and result artifacts |
| V4A improves over its archived matched-filter comparator on primary worlds | Positive saved synthetic comparison; audit required |
| Covariance fusion is universally superior | Unsupported |
| The physical pilot beats strong feature-fusion baselines | False for the recovered pilot |
| Physical results generalize to independent experiments | Not established |
| The method identifies latent mechanisms from arbitrary raw observations | Not established by indexed-sensor/template experiments |
| Conformal error control survives arbitrary shift | Unsupported |
| The project is journal-ready | Explicitly false in recovered gates |
