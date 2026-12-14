# Exploratory protocol — not the frozen confirmatory study

## Rieth data
- Prior numeric IDs 1–200 conservatively excluded globally. Training source 201–325 (125 numeric groups); development on testing source 326–350 (25 groups); calibration reserve 351–450 (100); test reserve 451–500 (50). Candidate allocation changed from PR #3 to address calibration shortfall and to allow transition development in the official test-source trajectories. No reserved groups read by campaign. Class/seed dependence unresolved; numbers of numeric groups are not claimed independent. The old study remains frozen. Use all 21 classes in the exploratory extension; hard faults are included and reported honestly.
- Source training trajectories contain 500 samples with fault introduced after 20; testing trajectories contain 960 samples, fault introduced after 160. Three-minute sampling. Twenty-sample windows and seven evaluation checkpoints relative to onset: −5, 0, 5, 10, 20, 40, 80. Train includes causal transition windows. True onset used solely for labels and offline checkpoints, not model input. The campaign is a checkpoint-aligned offline replay, not continuous deployment. Fault-free trajectories remain nominal. No independent window claim.
- Free channels: xmeas1–22 and xmv1–11; paid channels xmeas23–41. Budget of 0, 2, 5, 10, 19 unit-cost paid readings across seven checkpoints. Paid readings are current sample only. Full-history reference is distinct from 19 paid reads. All compared acquisition policies share budgets. Early isolation measured at checkpoints; unresolved separately reported; no interpolation. No true cost claims.
- Backbones: mask-aware MLP, GRU, window-convolution TCN-style model; seeds 11,23,47 for GRU, one seed for other models. Training loss is classifier CE plus a conditional Gaussian reconstruction term. Conditional estimate is not a forecast of a physical intervention. Fixed/random acquisition, conditional entropy and decision-aware score (expected max-posterior increase + 0.25 entropy gain); structural signature score used only on Chambers. Three quadrature points are an approximation; exact EDDI/GSM remain future comparisons. No model hyperparameter selected from held-out calibration/test. Do not use the exploration to retroactively alter existing claims.
- Stress: shared seeded 30% random dropout, Gaussian 0.3 train-SD, paid +0.5 SD bias, partial paid group outage, gradual +1 SD drift, 3-sample stale, first paid channel stuck. These are artificial perturbations of published data, not additional real physical failures. Acquisition outcome comparisons use paired traces; a grouped descriptive bootstrap uses numeric groups only. No formal confidence guarantee under unknown seed dependence.
- Revision: candidate argmax, confidence-threshold gates including never/always, and hindsight candidate-restricted oracle. Count harmful/beneficial changes against the contemporaneous label and preserve missed candidate corrections. Separate selective commitment coverage; the current implementation does not have a full stateful defer action. No risk certification from development. Diagnostic false alarms reported pre-onset separately.

## Physical benchmark replay
- Chambers: original development/strong test recordings from repository split, previously analyzed. Real physical intervention target classification, not industrial fault labels. Non-overlapping 20-sample windows. Physical signature score and class-shuffled signatures; matched graph encoder controls using shared target reachability (projection, permutation, self only). Do not claim this is direct sensor adjacency or a novel real-data replication.
- LiU-ICE: WLTP train → FTP-75 test for common nominal/f_pic/f_pim/f_waf classes; original prior-used records, exploratory. Causal 5 s windows (20Hz sampled every 5th sample, 20 values), stride 1 s. Label windows using the benchmark's onset and existing 15 s guard. Only one paid sensor. No guarantee generalizes to engine recordings.
- DTU: optional source checksum and manually reviewed schema; mode1 groups 1–50 train and mode2 groups 51–100 evaluation, same fault-specific magnitude. Twenty common fault IDs and pre-fault nominal segments; only 41 measured variables. No isolated nominal-only episodes. No independent test or actual transfer claim until verified.

## Experiment coverage
| ID | Implementation | Status before actual run |
|---|---|---|
| 01 oracle headroom | CPU logistic/HGB references and hindsight, GRU reference | Implemented; not benchmark executed |
| 02 early isolation | Rieth checkpoint replay | Implemented |
| 03 cost-constrained acquisition | fixed/random/entropy/decision-aware | Implemented pilot; exact EDDI/GSM absent |
| 04 temporal backbones | MLP/GRU/TCN-style, CPU logistic/HGB | Implemented subset; LSTM/Transformer not included |
| 05 physics ablation | Chambers signatures and graph projection controls | Implemented exploratory; single seed |
| 06 predictive evidence | conditional Gaussian current-value estimate | Implemented pilot; separate future forecast baselines absent |
| 07 revision risk | offline thresholds, missed changes, harm, coverage, oracle | Implemented exploratory; no certificate/full defer state |
| 08 difficult faults | all Rieth classes | Implemented |
| 09 corruption | seven shared stress types | Implemented subset of planned grid |
| 10 operating mode | optional checksum-pinned DTU modes 1→2 | Adapter implemented; schema review and files required |
| 11 Chambers physical | prior-recording shift and graph controls | Implemented exploratory |
| 12 LiU-ICE | common-class driving-cycle shift | Implemented exploratory |
| 13 data efficiency | 10%, 25%, 50% independent numeric training group subsets (independence not established) | Implemented, lower priority |
| 14 non-myopic | two/three-step acquisition lookahead | Not implemented; depends on pilot |
| 15 action-conditioned | validated intervention/simulator | Not implemented; requires separate protocol |

The ten-hour initial budget is a hard ceiling, with actual stage order dependent on preceding jobs and wall time. Not all listed jobs are guaranteed to fit. Do not present fixtures, skipped or failed stages as evidence. Freeze confirmatory protocol only after dataset/seed review and a team decision. For 100 calibration groups, even with zero harms a Bonferroni policy family of ten would require at least 104 independent groups for a 5% target at 95% confidence; if actual independence or sample feasibility fails, report empirical risk only.
