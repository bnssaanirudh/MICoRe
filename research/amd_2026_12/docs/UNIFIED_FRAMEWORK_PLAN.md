# Proposed unified risk-controlled sequential diagnostic framework

**Status: research plan only — 14 December 2026. No implementation, new experimental result, or unified certificate is claimed.**

The original frozen V8 selective-update study, its separate TEP run-harm calibration, and the AMD V1–V6 sequential robustness extension answer different questions. Retain their original evidence and protocols. The expanded report in [manuscript](../manuscript/) records the completed work.

## Proposed research question

Can a causal, budget-constrained sequential policy improve diagnosis while controlling the probability of at least one harmful revision in an independent run, compared with matched acquisition and revision controls?

## Proposed policy and evaluation

1. Maintain an incumbent diagnosis, causal observed-sensor history, remaining measurement budget, and a measurement quality estimate.
2. Use training-only estimates of incremental diagnostic utility to choose whether and which sensor to acquire. Respect an explicit per-run acquisition cost budget. Compare with fixed, random, entropy and no-acquisition controls under matched information and cost.
3. Score a candidate revision by correction probability minus a prespecified harm penalty times flip probability. Retain or abstain from a revision if estimated utility is insufficient. Compare with always-update, plug-in utility and matched threshold gates.
4. Freeze model, quality features, action space, thresholds, calibration order and endpoints before examining new confirmation data. Do not tune on existing protected V6 outcomes (IDs 451–500).
5. Calibrate run-level harmful-revision probability on demonstrably independent units using a prespecified risk-control procedure. Treat budget feasibility and risk validity as separate requirements. State assumptions; do not transfer the original TEP certificate to this new policy.
6. Report run-level harm, diagnostic utility, trajectory/final accuracy, early diagnosis, nominal false alarms, acquisition cost, and uncertainty using paired independent units. Include null or negative outcomes, training and inference costs, and physical recording-level split checks.

## Go/no-go before new GPU work

- Preserve private checkpoint and raw trace backups; verify hashes and full V2 evidence.
- Audit input whitelists and physical recording/feature leakage (particularly hydraulic valve), and verify simulator seed independence.
- Reconcile original study and extension scope with both authors; define a genuinely untouched evaluation cohort and justify sample size/power.
- Freeze a new protocol and compare with contemporary matched baselines. Existing protected outcomes remain descriptive evidence, not tuning data.
- Decide target journal and independently review references, attribution, claims and dataset rights. Control Engineering Practice remains the natural current fit; RESS, Information Fusion, TII and other more selective outlets require a sufficiently distinct contribution and validation.

No protected reruns, new formal claims, or submission implied by this plan.
