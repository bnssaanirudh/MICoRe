# V8.2 proposal revision addendum — draft for joint adoption

> **20 Dec update:** historical branch note. D-050/D-051 supersede the 1,800-independent-run certificate. The candidate acquisition split is withdrawn (including protected AMD IDs 451–500); see [qualification plan](../docs/qualification_2026-12-20.md). No new cohort is approved.

Prepared 12 December 2026 against repository `443653f`. **Not an approved V8.3 and not a replacement for the frozen proposal PDF.** Task 9.1 requires both members' agreement before editing the proposal. The original LaTeX/PDF and protocol remain unchanged.

## Proposed revision map

| V8.2 location | Proposed change | Authority |
|---|---|---|
| Executive summary / Abstract | Present the completed fixed-sensor selective revision study, the unsupported primary superiority claim, and separate TEP risk study | D-036, D-040, D-043, D-044 |
| Research questions and hypotheses | Retain the original hypotheses and identify outcomes; remove the implication that a non-significant utility contrast proves no transferable information | D-036, D-040 |
| Mathematical specification / Analytical synthetic benchmark | Keep theory as theory; move synthetic experiment evidence out of the paper, retaining code as internal checks | D-042 |
| Hierarchical gate / comparator table | Retain B0–B3, G0–G3; label G4/G5 as dropped after the feasibility check | D-032, Amendment 5 |
| Evaluation design / endpoints | Identify the held-out-pair result as primary, seen-pair as secondary; keep the frozen comparator and amended budgets | D-030, D-033–D-037 |
| Statistical risk control | Replace synthetic empirical support with the separately added TEP analysis; distinguish run harm from run loss and all stated assumptions | D-042–D-044, Amendment 10 |
| Physical benchmarks | Add TEP under a separate “published simulator risk benchmark” heading, not as another physical testbed | D-043 |
| Studies E6/E7 and decision gates | Record no-go C for superiority; certificate claims conditional on their assumptions; preserve failed tests and limitations | D-040–D-044 |
| Implementation / work plan | Distinguish completed research from planned workbench, competition entry, report and manuscript | Current task list |
| Publication / final decision | Use the selected near-null framing; no architectural or universal safety claim | `docs/paper_framing.md`; both members (D-062) |
| Statistical risk control (TEP unit) | State that the 21 class runs per simulation index share one seed; seeds (100 calibration, 100 test) are the independent unit; run-level certificate superseded | D-050, D-051, Amendment 11 |
| Sequential diagnosis extension | Add the AMD study (V1–V6, protected confirmation on numeric groups 451–500) as a separate study with its own limits; reported in its own paper, not in Paper 1 (D-063) | D-045–D-049 |
| Acquisition extension (V8 packet: acquisition policy, temporal GNN, world model) | Future work for this paper; engineering code kept, no real-data claim | D-056, D-062 |
| E5/RQ2 crossed-class explanatory analysis (task 11.2) | Proposed: drop from this study. It was never run, and running it now, after all outcomes are known, would be post hoc | D-062 (proposed) |
| Full synthetic gate, world-count and corruption replication (task 11.3) | Proposed: drop. Synthetic results are not paper evidence (D-042); the generators stay as internal software checks | D-042, D-062 (proposed) |

## Replacement abstract for review

Additional sensors can correct an industrial diagnosis but can also overturn a correct prediction. MICoRe-FUSE evaluates whether structural and statistical descriptors improve selective acceptance of sensor-augmented diagnoses through hierarchical transfer across disagreement pairs. The protocol-specified primary evaluation on Causal Chambers did not demonstrate superiority over the frozen non-physical comparator, and its learning-curve hypothesis was unsupported. The structural placebo finding was descriptive; the statistical descriptor block failed its placebo comparison. Simpler gating rules reduced empirical harmful revisions relative to always fusing. LiU-ICE provides exploratory engine evidence and distribution-shift tests. A separately added Tennessee Eastman simulator-data study evaluates run-harm calibration with the simulation seed as the independent unit (targets 10% and 5% certified, 2% not), with identical decisions from the descriptor gate and comparator. The study reports near-null findings, simple-rule baselines and the assumptions and limits of diagnostic revision risk control.

All numerical result tables should be generated from `results/`; use `docs/paper_framing.md` for the traceable claims and TEP caveats. No external literature from the idea packet is incorporated into the proposal until its audit row is cleared. Do not describe the proposed neural architecture or evidence-acquisition policy as completed work.

## Adoption record

- Anirudh: selected working paper framing on 12 December; proposal-addendum adoption not yet recorded.
- Akshat: framing acknowledged and acquisition extension frozen as future work, 22 December (D-062). The rows marked "proposed" (11.2, 11.3) need Anirudh's agreement before the LaTeX is edited.
- After joint adoption: edit the LaTeX, retain V8.2 as the historical version, rebuild, inspect every PDF page, and update task 1.5 with the human reviewer and disposition.
