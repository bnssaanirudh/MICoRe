# MICoRe-FUSE completion plan — 13 December 2026

> **20 Dec update:** historical branch note. D-050/D-051 supersede the 1,800-independent-run certificate. The candidate acquisition split is withdrawn (including protected AMD IDs 451–500); see [qualification plan](../docs/qualification_2026-12-20.md). No new cohort is approved.

This plan implements the authorised acquisition workstream (EXT-048). It separates
software implementation, measured research outcomes, integration and final delivery.
The older fixed-sensor study remains frozen; its failed superiority test is retained.
No dates below imply an unattended job or a promised positive result.

| Order | Work | Exit evidence | Compute |
|---|---|---|---|
| 1 — active | Reconcile V8.2 and the 11 December packet; make missing E5, synthetic ladder and delivery work visible. Implement causal masked-history features and offline sequential revision accounting. | Explicit scope ledger; validated masks, stale/missing readings, state continuity, HR/BR/neutral/deferral counts and denominators. No model training. | CPU |
| 2 — blocking training | Restore checksum-pinned TEP raw/converted files. Verify conversion and metadata grid, prior use and seed dependence across fault classes. Specify initial sensors, costs, horizons, classes, grouping, primary comparison, calibration procedure and effect criteria. | Audited source/seed register plus committed protocol and split hashes. A numeric run ID is not proof of independence; the current split is candidate only. | CPU + disk; R or separately verified conversion |
| 3 | Implement train-only classical and masked models, then a small temporal comparator. Connect model input exclusively to replay observations. | Run-level development metrics, confusion, timings, configurations and provenance; all learned preprocessing behind leakage guards. | CPU initially; optional small GPU for temporal model |
| 4 | Fixed/random/entropy/structural policies and proposed discrimination policy; integrate initial/retain/revise/defer. | Matched-budget cost/isolation-delay curves, revision harm and benefit at comparable coverage; explicit source for structural signatures and conditional distributions. | CPU |
| 5 | Freeze policy family and calibrate on representative independent groups. Add fixed outage/noise/delay/shift schedules. | Untouched test outputs with grouped uncertainty, adverse results and no-certificate fallback. Resolve balanced-class pooling assumptions before guarantee language. | CPU |
| 6 | Persistence/linear forecasting, then compact GRU/TCN and physical/no/random graph ablations. | Keep complexity only if it improves prediction and/or downstream acquisition under the frozen criterion. Conditional action model remains optional. | CPU baselines; optional T4-class GPU |
| 7 | Complete Streamlit diagnostic replay and portable packaging; implement competition adapter after current harness confirmation. | Actual model hypotheses, observed/predicted distinction, gate reasons, costs, reset/error handling, metrics, startup/performance evidence. No fabricated diagnostic display. | CPU |
| 8 | Independent rerun, source/number/licence audit, adopted proposal revision, TARP report, manuscript and presentation. | Reproduction manifest; reviewed claims and limitations; report/demo; final author review. Competition delivery follows its confirmed deadline. | CPU + model reruns if justified |

## Scope ledger

| Specification | Status and remaining obligation |
|---|---|
| V8.2 E1–E4 | Main data/structure/analytical and baseline work exists. Historical V4A recovery remains limited; the complete synthetic gate/world-count/corruption ladder is not demonstrated by generator checks. |
| V8.2 E5 / RQ2 | Crossed-class mixed model is specified, but no dedicated implementation/result was found. Keep as an unresolved obligation; any new analysis after observed outcomes must be labelled accordingly. |
| V8.2 E6 | Primary transfer/placebo/learning comparison executed; superiority unsupported. G4/G5 explicitly dropped (D-032); implemented pair-count learning curves do not fulfil every recording-count curve originally proposed. |
| V8.2 E7 | Shift and calibration results exist with amendments. Synthetic results are internal only (D-042); separate TEP risk wording awaits assumption review. |
| V8.2 E8 and delivery | Competition adapter/harness evaluation, full diagnostic workbench, report, manuscript and independent rerun remain open. |
| Packet E00 | Extension source/split readiness partial; simulator validation conditional. |
| Packet E01–E06, E09 | Core scientific implementation remains pending. Old static models and TEP fixed-sensor calibration are reusable evidence, not results for the new sequential system. |
| Packet E07/E08/E12 | New robustness and independent reproduction pending; old shift results do not cover the new policies. |
| Packet E11 | Viewer/manual sensor replay partial; full diagnostic/performance demo pending. |
| Packet E10 | Optional action-conditioned study; no validated simulator or result. |

## First implementation slice

`acquisition/features.py` exposes a deterministic feature vector of revealed history:
current value, reveal and availability masks, last observed value, age, window mean,
standard deviation, slope and reveal/availability fractions. A paid missing reading is
distinct from an unqueried channel and an observed zero. These are untrained engineering
features, not a frozen research feature-selection decision.

`acquisition/evaluation.py` validates initial/retain/revise/defer state transitions and
scores a saved trace against separately supplied truth. It reports counts and explicit
denominators, with undefined rates as null. Deferral is not a correct diagnosis. Multiple
harmful changes within one episode count once in the harmful-episode fraction. Episode
IDs do not establish independent runs; no interval or certificate is produced here.

Offline CLI (JSON arrays; truth rows contain episode, step, label):

```sh
python tools/evaluate_revision_trace.py --trace decisions.json --truth labels.json --output summary.json
```

Trace rows contain episode, step, previous, candidate, action. Start without a committed
label. Deferral clears commitment; a later commitment uses `initial`. Interleaved
episodes are permitted; steps must strictly increase within each episode. True labels
may change at fault onset. No ground truth enters the feature/policy interface.

## Blocking inputs and integration

TEP raw/derived files and R are absent in the inspected local environment. The source
metadata check and fixture-grid tests do not complete real-data readiness. Continue
engineering work while resolving those inputs; do not train or reopen old test data as
fresh confirmation. Native Git fetch currently fails DNS; connected GitHub reads provide
the pinned latest source. Existing draft PRs #1–#3 remain open; this plan does not approve
or merge them or invent team acknowledgement.

The current candidate has only **50 numeric calibration groups** when fault classes
sharing an ID are grouped conservatively. Under the packet's illustrated Bonferroni
procedure, even zero harmful episodes need 59 independent groups for one fixed policy,
or 104 for ten policies, at a 5% target and 95% confidence. Thus that candidate cannot
meet the illustrated target even in the best case. This is planning arithmetic, not
a certificate and not a verdict on the old fixed-sequence study. Resolve grouping and
reallocate the candidate split before freezing, or explicitly report infeasibility.
Run `python tools/check_extension_readiness.py`; exit code 2 means training remains
blocked. The checker opens metadata/manifest bytes, not new signal columns.
