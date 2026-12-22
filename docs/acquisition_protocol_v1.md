# Acquisition v1 — engineering replay protocol

Date: 12 December 2026. Status: **engineering contract; no model fitting, tuning or hypothesis test authorised by this protocol**. The research extension requires the split/design freeze in task 10.3 and a separate research protocol before performance comparisons. This file's hash is recorded in decisions before the engineering smoke is run.

## Data boundary

- `Episode` holds time-ordered sensor values and channel names, with no labels. It is held by the replay engine, never passed to a policy.
- A policy receives only an immutable `Observation`: revealed history, a separate revealed mask, currently feasible query names, public per-channel costs, current time and remaining budget. No run ID, fault label, onset label, future timestamp or hidden value is a model input.
- Raw missing readings are `None`. Unqueried readings also display `None`, but the revealed mask distinguishes them. Querying a missing reading still incurs cost: the outcome was not known before acquisition.
- Python object introspection is not a hostile-code security sandbox. The leakage guarantee is the tested supported API boundary; run third-party policies separately if adversarial isolation is required.

## Time and cost

Initial sensors are revealed free at the current sample. A query reveals one channel at the **current sample only**. It cannot retrieve future samples or previously unobserved history. Repeating a query at the same sample returns cached evidence without another charge. At the next sample, that channel must be queried again. Revealed old measurements remain in history and are not silently filled forward.

Costs are positive declared proxy units per additional channel-sample; budget is per episode. Decimal accounting prevents fractional-cost rounding from permitting overspend. Costs and budget are not financial or measured bandwidth claims. Invalid or unaffordable actions leave state unchanged. `reset()` restores the initial sample and entire budget. The seeded-random policy is a fresh instance per run/reset in the experiment runner.

## Engineering smoke specification

- Dataset: manifest-verified Causal Chambers interventions; recording `blue_mid`, a member of the old locked development set.
- Signals: the old S (`ir_1..3`, `vis_1..3`) free; G (`angle_1`, `angle_2`, `current`) queryable. No target/configuration fields enter observations.
- Read the first 64 time-ordered rows. Replay with a total budget of 12 proxy units, each G query costing 1. Fixed order is the stated G order; seeded-random uses seed 20261212.
- Record trace hashes, steps, charged/cached queries, missing observations and total/remaining budget. Check that repeated executions with the same seed match.
- This smoke tests mechanics on published development data. It reports **no fault accuracy, acquisition benefit, learned-model result or risk certificate**. The 64-row selection and proxy cost are engineering choices, not statistical endpoints.
- Any CLI request for a recording outside the locked development allowlist must fail **before loading signal values**.

## Subsequent research freeze

Complete task 10.3 before training: document the TEP release, previously exposed run IDs, exact disjoint extension splits, nominal/fault classes, onset rule and initial evidence. Freeze the real primary acquisition comparison and calibration family separately. Keep every failed comparison and label reused data as exploratory.
