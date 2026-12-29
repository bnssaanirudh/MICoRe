# Project definition

## Goal

Decide, for each disagreement between an incumbent fault classifier and a sensor-augmented (fused) classifier, whether to accept the fused diagnosis. Test whether physical knowledge improves that decision for rare and previously unseen disagreement pairs, compared with matched non-physical transfer.

## Research questions

- **RQ1 (empirical):** When does adding a prespecified sensor group improve fault isolation on independent recordings?
- **RQ2 (explanatory):** Do structural isolability and incremental statistical distinguishability explain where confusion between competing faults drops, after accounting for baseline separation and training evidence?
- **RQ3 (methodological, primary):** Does hierarchical physics-informed transfer improve the utility of diagnostic updates for rare and unseen disagreement pairs, compared with equally regularised non-physical alternatives?

The hypotheses (H1–H5), endpoints and comparators are defined in the proposal. They are frozen in [docs/protocol.md](docs/protocol.md) (git tag `protocol-v1`, D-024).

## Scope

In scope:
- Closed-set, single-fault classification, plus nominal operation where a benchmark has it.
- Disagreement pairs are combinations of known classes. Unseen pairs are pairs withheld from gate training, not unseen faults.
- Utility U_β = correction − β·harm, with β = 2 as the primary value and β = 1 and 5 as sensitivity values.
- Formal finite-sample risk certificates only where the independent-unit assumptions hold: on Tennessee Eastman, with the simulator seed as the independent unit: runs sharing a run number share a seed across classes (D-043, EXT-050, EXT-051). Physical risk (Chambers) is reported empirically (D-042).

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
| LiU-ICE 2027 training data | Industrial validation (exploratory) | y_p_ic, y_p_im, y_W_af, y_omega_e, y_alpha_th, y_u_wg, y_wfc (D-022; CSV names in D-020) | y_T_ic (D-022) | Linköping University diagnostic competition page; 41 CSV recordings |
| Tennessee Eastman (Rieth et al. 2017) | Retrospective risk calibration over 100 seed groups (Amendments 10 and 11, reported separately) | xmeas_1–22, xmv_1–11 | xmeas_23–41 (composition analysers) | Harvard Dataverse doi:10.7910/DVN/6C3JR1, public domain |
| Synthetic Gaussian and structured worlds | Internal analytical checks only; not paper evidence (D-042) | Generated | Generated | This project |

## Deliverables

1. Proposal V8.2 (`proposal/`).
2. Frozen protocol (`docs/protocol.md`).
3. Python package (`src/micore_fuse/`) with tests. It must run on a CPU and be reproducible from `data/manifests/`.
4. Results tables and figures generated from frozen outputs (`results/`).
5. SafeProcess 2027 LiU-ICE competition entry: code, results, and a technical description of at most 2 pages, due 29 April 2027.
6. Diagnostic workbench demo (`workbench/`).
7. TARP final report and review (around April 2027).
8. Journal manuscript for Control Engineering Practice (Paper 1: Studies A and B, D-063). It is submitted only if the evidence gates pass. The AMD sequential study is a separate future paper.

## Constraints

- Two people. Standard laptops (CPU only). Public data only, with licences and checksums recorded.
- Paper evidence comes only from published datasets, including published reference benchmarks used by nearby journals; data we generate ourselves are never evidence (D-042).
- Use only the provided training data for the competition entry. The secret test data is never available.
- Material in `history/` is never edited.
- Protocol, splits and the comparator-selection rule are frozen and committed before any model is tuned. Held-out recordings and pairs are not opened until the primary comparison.
- Negative results are kept and reported.

## Team

Akshat Agrawal (23MIC0079) and Badampudi Agasthya Anirudh (23MID0054). No fixed roles: tasks are done in the order of `tasklist.md`, and each member reviews the other's results before a gate is marked passed.

## Acquisition extension authorised 12 December 2026

**Status 22 Dec: frozen as future work (D-062).** Its engineering code and fixture tests stay; no real-data fitting and no paper claim.

The supplied V8 packet is now being implemented as a separate workstream (EXT-048), following [the staged plan](docs/acquisition_implementation_plan.md). Its objective is budgeted evidence acquisition and calibrated retain/revise/defer decisions, with predictive/graph components included only after justified ablations. The earlier scope and benchmark roles above describe the completed fixed-sensor study. The extension needs its own split and research-protocol freeze; its initial [engineering contract](docs/acquisition_protocol_v1.md) permits only a development replay smoke, without model fitting or scientific performance claims.
