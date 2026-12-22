# Review of the supplied 11 December team packet

Reviewed the attached `MICoRe_FUSE_V8_Team_Idea_Packet.md`, dated 11 December 2026, including its architecture, experiment register, calibration illustration and interface contracts. This supplements the [scope reconciliation](team_reconciliation_2026-12-12.md).

The packet is a coherent proposed extension. It is not an accurate status report of the completed fixed-sensor study: its own opening status says experiments are pending, and its section 8 says no external benchmark result has been obtained. The repository already contains those results under a different protocol. Retain the packet as a future design; use the repository's dated decisions for current claims.

| Packet location | Assessment | Required action before implementing that extension |
|---|---|---|
| 6.4: conditional distinguishability | A structural signature cannot by itself supply the conditional measurement distributions in the score. | Specify and validate the distribution estimator on development runs; compare against a simple structural policy. |
| 6.5: world–action model | Correctly distinguishes sensor queries from physical actions and predictions from actual evidence. Neither model has run in the current study. | Keep forecasting and intervention claims separate; require a validated simulator and untouched evaluation conditions for the latter. |
| 6.6: acquisition objective | Information gain and pair discrimination can count related information twice; coefficient and cost units are not frozen. | Define a small policy family, actual/proxy costs and independent splits before collecting extension results. |
| 6.7: harmful-episode calibration | Correctly distinguishes run-level harm from harm conditional on accepting a revision. The zero-error illustrations are arithmetically correct: 59 independent episodes for one policy and 104 for ten Bonferroni-tested policies at a 5% target and 95% confidence. | Do not substitute the existing TEP fixed-sequence design for the packet's Bonferroni design; they are different procedures. Justify the calibration population and independence assumptions. |
| 8–10: dataset roles, RQs and acceptance gates | TEP-primary, packet RQ1–RQ5 and gates G0–G7 do not match the completed study's primary Chambers endpoint and gates A–E. | Use a separately versioned protocol and new evaluation data. Do not relabel the opened test sets as unseen. |
| 11.2: observe/diagnose/evaluate interfaces | Keeping labels and future values out of the policy API is a useful engineering boundary. | Test hidden-channel access, time causality, budget enforcement and reset behavior before any acquisition experiment. |
| 12: dashboard example | The illustrated probabilities and episode are explicitly invented. | A demo of completed work must use recorded outputs; do not present the example as measured performance. |
| 17–19: novelty and references | Architecture combinations and calibration alone do not establish novelty; the packet also says this explicitly. | Complete the source register and objective-level closest-work comparison before a priority claim. |

Recommended sequence: complete the current near-null paper and risk-assumption review; build the replay demo of the implemented method; then decide whether a narrowly defined acquisition pilot merits a fresh study. A temporal GNN and world model should earn inclusion by improving that pilot's decisions, not be treated as prerequisites for writing up the existing evidence.

Follow-up: the user requested implementation after this review. EXT-048 and the [implementation plan](acquisition_implementation_plan.md) now authorise the separate workstream, starting with the engineering replay boundary. This does not turn the proposed experimental claims into completed findings.
