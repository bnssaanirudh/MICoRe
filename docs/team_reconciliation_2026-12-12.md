# Team reconciliation and cross-check — 12 December 2026

> **20 Dec update:** historical branch note. D-050/D-051 supersede the 1,800-independent-run certificate. The candidate acquisition split is withdrawn (including protected AMD IDs 451–500); see [qualification plan](../docs/qualification_2026-12-20.md). No new cohort is approved.

Reviewed repository baseline: `443653f258bdaf7a145c71d292ccebf2688ba4bf` on `main`. The old local checkout was `d4e3f54`. Native `git pull` failed with `getaddrinfo() thread failed to start`; current text files were read through the GitHub connection at the pinned baseline. That initial review used a source snapshot. Follow-up on 12 December: network access recovered; a full `git fetch --refetch origin main` repaired missing delta bases in the old partial checkout, and `git pull --ff-only origin main` succeeded at `443653f`. Work continues on the fetched PR branch. This is still not an independent experiment rerun.

The 11 December **MICoRe_FUSE_V8_Team_Idea_Packet.md** (60,255 bytes, supplied in the project files) explicitly labels itself a proposed architecture. Its contents were compared with `project.md`, the amended protocol, D-036–D-044 and the frozen outputs.

## Reconciliation

| Packet proposal | Completed study | Action for the current paper |
|---|---|---|
| TEP as the main end-to-end benchmark | Chambers is primary; LiU-ICE exploratory; TEP is the separate Amendment 10 risk study | Keep these roles and disclose when TEP was added. |
| Temporal GNN / GRU / TCN, graph ablations | Matched logistic/HGB classifiers and hierarchical gates | Do not describe neural encoders as implemented. |
| Compact predictive world–action model | No forecasting or action-conditioned model evaluated | Future study requiring a fresh protocol and untouched evaluation data. |
| Budgeted evidence acquisition, cost/delay comparison | One fixed added sensor group; accept/retain on disagreements | No evidence for measurement selection, savings or active control. |
| Retain/revise/defer and unknown-fault candidate | Closed-set retain/revise; unseen pairs are combinations of known classes | Defer and open-set claims remain untested. |
| Numerical residuals and physics-enriched classifiers | Structural descriptors retained; G4/G5 dropped for unavailable numerical model components (D-032) | Explain feasibility limit; do not insert a learned proxy as equivalent physics. |
| Calibration and risk–coverage | TEP fixed-sequence run-harm study; physical harm descriptive | Keep assumptions and the 2.11% test estimate at a 2% target visible. |
| Interactive monitoring prototype | Workbench and competition adapter remain future deliverables | Demo must replay the actual implemented method. |

The packet's RQ1–RQ5 and gate names describe a different study and must not replace the completed study's frozen H1/H2/H5 or gates A–E. Additional architecture work can be a follow-on; it cannot turn the opened test sets into fresh confirmatory data.

## Cross-check performed

- Read current baseline/loader/pipeline/leakage code and locked splits; HGB explicitly disables early stopping and uses 200 iterations.
- Verified SHA-256 and size of all locally available raw files against the manifests: Chambers interventions, Chambers ground truth, and LiU-ICE training data. Manifest hashes equal the corresponding frozen phase-3/primary-output provenance hashes.
- Checked the stored phase-3 counts and eligibility rule: Chambers has 52 eligible pairs (≥20 events, ≥2 recordings), above gate B's floor of 30; LiU-ICE has 10 eligible pairs. This is a cross-check of frozen outputs, not an independent refit.
- Ran the current test suite under Python 3.13 with NumPy 2.4.6, SciPy 1.18.1 and scikit-learn 1.7.2: **52 passed**, excluding `tests/test_structure.py`. Those were the initial Python 3.13 checks. Subsequently recovered the existing Python 3.12 dependency environment with Fault Diagnosis Toolbox 0.12.6: all 55 original tests passed, then all 62 tests passed after adding the seven reporting checks. The three structure tests are now executed successfully.
- No TEP rerun: its raw/derived files are absent locally, Rscript is unavailable, and host network access failed. The README's download/conversion commands remain authoritative.
- Existing primary and TEP result provenance is clean. The seen-pair secondary result's historical dirty-tree caveat remains D-035; this review does not remove it.
- TEP certificate selections were checked from the saved calibration counts, not by refitting models or reopening raw signals.

## Proposal review disposition

Request changes before approval: V8.2's abstract, synthetic sections, risk-control scope, G4/G5 rows and planned-versus-completed wording are stale. The draft addendum lists exact replacements. The statement after the hypotheses that failure of H1 implies “no transferable update information” is stronger than a non-significant utility test permits; replace with “no demonstrated utility improvement under this protocol.”

Task 1.5 still requires an actual human PDF read. Task 3.4 has automated evidence for A/B but remains open for member acknowledgement and the recorded structure-check evidence. Do not label either a completed human review.

## Team acknowledgement still needed

Anirudh selected the near-null plus separate TEP framing on 12 December. Akshat should acknowledge the framing and reconciliation, review the proposed addendum, and record his review of A/B and the proposal. This document prepares that handoff; it does not claim a message was sent or that both members have approved it.
