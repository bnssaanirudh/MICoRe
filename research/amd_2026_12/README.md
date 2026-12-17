# MICoRe-FUSE — AMD research extension (December 2026)

This directory preserves the separate V1–V6 AMD investigation of temporal modelling, budget-constrained acquisition, sensor corruption, and adaptive routing. It does not replace the original V8 frozen protocol, physics-gate near-null result, or original TEP run-harm results (whose certificate was later re-analysed with seeds as the unit, D-051). It is secondary/post hoc relative to that study.

## Status and evidence

- 6,101 completed campaign jobs in total (training, evaluations, gates, ablations and confirmations, not 6,101 independent experiments).
- V6: 1,513 exploratory jobs and 360 protected evaluations, 144 training runs and 3,270 training epochs. One recovered MIOpen failure, no incomplete attempts.
- Protected TEP: 50 reserved numeric groups 451–500, 1,050 episodes; 8/16 free sensors, TCN/Transformer, seeds 11/23/47, three model variants, five conditions, budgets 0 and 5.
- The 360 evaluations are completely enumerated in `tables/protected_jobs.csv`; `tables/protected_groups.csv` contains 18,000 paired group records. `tables/protected_summary.csv` and `tables/protected_contrasts.csv` are derived, not additional experiments.
- Full compact V6 exploration and confirmation archives are present and are verified against their original manifest hashes. Earlier campaigns' compact archives are also preserved, with the V1 archive explicitly derived from the larger original and V3.1 stored as exact ordered parts.

## Directory map

| Path | Contents |
|---|---|
| `source/` | Archived source packages, run scripts, tests, original and patched V6 source |
| `evidence/` | Original compact metric archives, frozen protocol, run hashes, archive inventory, patch record, paired statistics, physical inventory |
| `evidence/public_archive_layout.json` | V3.1 exact-part layout; CPU JSON subset and explicit private omissions |
| `tables/` | Complete protected jobs/groups, summary, descriptive paired contrasts and exploratory summaries |
| `figures/` | Three vector figures derived from the protected tables |
| `scripts/` | CPU verification, table regeneration and figure generation |
| `docs/` | Claim boundaries, paper scope, reproduction and backup instructions |

## Reproduce the protected tables without a GPU

From the repository root:

```bash
python research/amd_2026_12/scripts/verify_and_summarize.py
python research/amd_2026_12/scripts/paper_analysis.py
python research/amd_2026_12/scripts/make_paper_figures.py
```

The first script requires Python 3.12+ and the standard library only. The second requires NumPy, the third NumPy and Matplotlib. Run them in the repository's established environment or install those libraries in a separate environment. `verify_and_summarize.py` checks the compact archive bytes and the complete manifests where available; it transparently joins the three V3.1 parts in memory. It verifies the frozen protocol, patched V6 source, protected numeric IDs, exact job combinations and acquisition costs, then regenerates the protected job/group/summary tables. It does not train or change a protected model.

## Scientific guardrails

Drift-aware training has the strongest confirmed corruption improvement; routing primarily restores clean-data performance, with modest overall gains. Explicit cache and multi-query planning have near-null incremental evidence. Physical models show mixed results; audit the unusually high hydraulic valve score. The joint detection/revision mechanism is not a formal safety certificate. Descriptive bootstrap intervals cluster by numeric group; cross-fault simulator seed independence is not certified. Do not retune on protected outcomes.

See [claim register](docs/CLAIMS.md), [paper assets](docs/PAPER_ASSETS.md), [reproduction](docs/REPRODUCE.md), and [private backup requirements](docs/BACKUP_REQUIRED.md).

## What is not in the public repository

No raw published datasets, trained model checkpoints, full raw GPU prediction traces, credentials, or large full result archives. Four JSON records from the V1 CPU archive are included; its two prediction NPZ files and run logs remain in the separate private handoff. The original full V2 upload was truncated; retain or replace the full server output before instance deletion. The compact results are sufficient to regenerate the protected tables, but not a substitute for a complete independently reproducible training run. Preserve full private backups, verify physical splits and dataset terms, reconcile with the original study and obtain author review before submission.

## Expanded author-review manuscript

[Report PDF](manuscript/expanded_report.pdf) · [LaTeX and figure assets](manuscript/) · [Proposed next research framework](docs/UNIFIED_FRAMEWORK_PLAN.md). The 58-page report includes 43 vector figures, 31 tables and nine expanded analytical CSVs. No original protocol or protected outcome has been modified.
