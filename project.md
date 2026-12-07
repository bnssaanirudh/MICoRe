# Project definition

## Goal

Decide, for each disagreement between an incumbent fault classifier and a sensor-augmented (fused) classifier, whether to accept the fused diagnosis. Test whether physical knowledge improves that decision for rare and previously unseen disagreement pairs, compared with matched non-physical transfer.

## Research questions

- **RQ1 (empirical):** When does adding a prespecified sensor group improve fault isolation on independent recordings?
- **RQ2 (explanatory):** Do structural isolability and incremental statistical distinguishability explain where confusion between competing faults drops, after accounting for baseline separation and training evidence?
- **RQ3 (methodological, primary):** Does hierarchical physics-informed transfer improve the utility of diagnostic updates for rare and unseen disagreement pairs, compared with equally regularised non-physical alternatives?

The hypotheses (H1–H5), endpoints and comparators are defined in the proposal. Before any tuning they will be frozen in `docs/protocol.md`.

## Scope

In scope:
- Closed-set, single-fault classification, plus nominal operation where a benchmark has it.
- Disagreement pairs are combinations of known classes. Unseen pairs are pairs withheld from gate training, not unseen faults.
- Utility U_β = correction − β·harm, with β = 2 as the primary value and β = 1 and 5 as sensitivity values.
- Formal finite-sample risk certificates only where the independent-unit assumptions hold (synthetic studies). Physical risk is reported empirically.

Out of scope:
- Autonomous control.
- Safety certification.
- Open-set or unseen-fault recognition.
- Causal discovery.
- Hardware deployment.

## Benchmarks

| Benchmark | Role | Incumbent sensors S | Added group G | Source |
|---|---|---|---|---|
| Causal Chambers `lt_interventions_standard_v1` | Primary methodological | ir_1..3, vis_1..3 | angle_1, angle_2, current | Gamella et al., Nat. Mach. Intell. 2025; MD5 `476664d024f88e8b7640998bb5e9ee33` |
| LiU-ICE 2027 training data | Industrial validation | Must keep ypic, ypim, ywaf | Thermal/context or control signals (frozen in the protocol) | Linköping University diagnostic competition page; 41 CSV recordings |
| Synthetic Gaussian and structured worlds | Analytical checks and risk certificates | Generated | Generated | This project |

## Deliverables

1. Proposal V8.2 (`proposal/`).
2. Frozen protocol (`docs/protocol.md`).
3. Python package (`src/micore_fuse/`) with tests. It must run on a CPU and be reproducible from `data/manifests/`.
4. Results tables and figures generated from frozen outputs (`results/`).
5. SafeProcess 2027 LiU-ICE competition entry: code, results, and a technical description of at most 2 pages, due 29 April 2027.
6. Diagnostic workbench demo (`workbench/`).
7. TARP final report and review (around April 2027).
8. Journal manuscript for Control Engineering Practice. It is submitted only if the evidence gates pass.

## Constraints

- Two people. Standard laptops (CPU only). Public data only, with licences and checksums recorded.
- Use only the provided training data for the competition entry. The secret test data is never available.
- Material in `history/` is never edited.
- Protocol, splits and the comparator-selection rule are frozen and committed before any model is tuned. Held-out recordings and pairs are not opened until the primary comparison.
- Negative results are kept and reported.

## Team roles

| Member | Lead areas |
|---|---|
| Badampudi Agasthya Anirudh (23MID0054) | Data acquisition and manifests; FDT and Chambers structural analysis; physical baselines; V4A recovery |
| Akshat Agrawal (23MIC0079) | Mathematical specification; descriptors; hierarchical and matched gates; synthetic benchmark; calibration; learning curves |
| Both | Protocol freeze; cross-checking each other's results; competition entry; workbench; TARP report; manuscript |
