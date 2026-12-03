# Latest evidence

Different versions use different endpoints and cannot be pooled.

## V4A synthetic campaign

Recovered locally: 290/290 units, 32 primary worlds. AP means were recomputed from saved predictions before disconnection. Original ZIP upload remains pending.

| Method | Mean AP |
|---|---:|
| V4_sparse | 0.9318434265373086 |
| Joint matched filter | 0.9209456925327578 |
| Diagonal sparse | 0.8647456679105379 |
| Graph-free sparse | 0.8338398475444475 |
| Graph-robust lower | 0.9301784421460437 |
| Mixture diagnostic | 0.9277212859334985 |
| V3-inspired residual | 0.8442978060029588 |
| HGB | 0.721408224729224 |
| Weak logistic | 0.5681236785462364 |
| Source 0 | 0.7699141101910278 |
| Source 1 | 0.7376863883493491 |

Paired AP delta versus joint matched filter: 0.010897734004550758; archived world-bootstrap 95% interval [0.009239605641913241, 0.01246798659571917]. Versus diagonal sparse: 0.06709775862677084, interval [0.06401745762733972, 0.0702326347306274]. Mean deltas were checked; bootstrap intervals were not recomputed.

Saved gate: `paper_claims_allowed=false`; independent review, original V3 artifacts, valid physical benchmarking, proofs, and novelty review remain required.

## V4B physical/external campaign

Complete original [ZIP](../archives/MICoRe_FUSE_V4B_Results.zip). Endpoint: assigned condition/fault target ranking, not individual compliance or graph inference.

| Method | Target AP | Top-1 on intervention |
|---|---:|---:|
| Full covariance template | 0.46593265086608193 | 0.5408333333333334 |
| Diagonal template | 0.35731652569615724 | 0.46166666666666667 |
| Sensor-only logistic | 0.4038976556921241 | 0.44083333333333335 |
| Sensor-only HGB | 0.39868593497722865 | 0.405 |
| Image/second-source logistic | 0.6347578319376201 | 0.5741666666666667 |
| Image/second-source HGB | 0.6070644951571353 | 0.5591666666666667 |
| Early-fusion logistic | 0.6531903018436126 | 0.5908333333333333 |
| Early-fusion HGB | 0.6291800550273424 | 0.5766666666666667 |
| Late-fusion logistic | 0.6099401826619406 | 0.5675 |

1,440 test rows. Full covariance trails early-fusion logistic by about 0.18726 AP. First 60% train, last 20% test, middle 20% gap, with one experiment per regime: within-experiment temporal pilot, `independent_run_validation=false`. External worlds verified: 0/12. PRONTO blocked for missing verified episode labels/synchronized manifest. `journal_ready=false`.

## Earlier evidence and limits

Prototype joint AP 0.9290 vs independent 0.9283, with joint AUROC slightly lower. V3 N11 AP 0.6240 vs weak logistic 0.6188 over 12 worlds, delta 0.0052 and interval [−0.0049, 0.0157]. Covariance-feature ablations did not isolate its contribution. Graph omissions caused downstream false alarms; historical control shift raised false alarms from 9.8% to 30.4%.

Historical KG ten-seed aggregates were internally consistent, but complete original per-method predictions/checkpoints were not recovered. Universal covariance superiority, independent physical transfer, unrestricted latent identifiability, shift-robust calibration, and journal readiness remain unestablished.
