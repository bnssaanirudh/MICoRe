# V8 sequential acquisition qualification — 20 December 2026

## Separation and evidence gates

This is a **prospective engineering protocol draft**, not an approved research split. Main's
fixed-sensor protocol (including Amendment 11), historical files, and AMD protected
results are immutable. The three stacked PRs #1–#3 are integrated separately with
main 571db11; branch decision IDs are namespaced EXT-*. Coauthor review is required
before accepting a widened paper scope. Do not submit the manuscript.

The earlier extension candidate included AMD V6 protected IDs 451–500 as its test set.
D-050 proves same-number fault episodes share a seed within each source; training and
testing sources have distinct prefixes. For conservative exclusion across sources,
the previous fixed study uses IDs 1–200, AMD fit/gate/development uses 201–350, AMD
reserved calibration uses 351–450 and protected confirmation uses 451–500. Reservation
is not proof of actual exposure, but reserved groups cannot be reassigned without a
complete authenticated prior-use audit. No existing numeric group is automatically
approved. The readiness CLI exits 2; this document does not authorise fitting on TEP.

## Required independent cohort
Obtain an independently sourced published cohort with seed-to-episode and source hash
manifests; verify prefix fingerprints, disjoint seed IDs across all roles, complete
fault-group membership, horizon, source licences, conversions and no prior exposure.
Freeze source, role manifests, model configuration, acquisition budget, policy family,
endpoints, costs and seed before opening confirmation signals. If unused training
source seeds can be proven fresh after audit, separately justify source-shift and
horizon differences; this is not presumed. Never tune on old protected outcomes.

Proposed once qualification passes: seed-grouped train/development/calibration/test;
calibration minimum 104 independent representative seeds for ten locked candidate
policies at alpha=.05/delta=.05, and at least 100 test seeds; power and population
assumptions must be reviewed before freeze. The conservative binary loss is any
harmful accepted revision across the seed's complete class bundle; this is a new
estimand, not D-051's mean class-run harm. Use exact one-sided binomial bounds with
Bonferroni over the fixed candidate family. No passing policy => retain incumbent
(no scientific certificate is issued for a default or synthetic run).

## Engineering qualification
Use only generated deterministic fixtures, clearly separated from paper evidence.
Train logistic masked-history and small temporal masked baselines on fixture training
groups, fit scaling and conditional sensor models on train only; compare fixed/random/
entropy-surrogate and forecast utility acquisition under identical query budgets,
time horizons and query opportunities. Include no-acquisition comparator; report cost,
trajectory accuracy, net revision utility, harmful episodes, and seed-group counts.
A frozen candidate family must be set before any calibration or test. Forecast/graph
components are optional engineering ablations; real benchmark benefit and independent
replication remain unestablished. No safety, deployment, or competition claim.

## External dependencies
- Full private AMD trace/checkpoint recovery: keep archives outside this public Git
  repository and verify original checksum, archive integrity, expected member inventory.
- Manuscript remains author review, per Anirudh's instruction.
- SafeProcess adapter contract is provisional until current official harness and
  feature schema are confirmed; local contract tests are not official Docker scores.
