# Paper 1 supplementary methods and evidence map
Author-review supplement; not a new experiment. Use with the candidate manuscript, locked requirements and immutable results in the producing Git commit. All paths are relative to repository root. Do not interpret repeated windows, policy records or overlapping folds as independently sampled units.

## S1. Estimands and gate calculations

For each eligible disagreement, define correction C=1 if the added-sensor classifier is correct, and flip H=1 if the incumbent is correct; both are zero if both diagnoses are wrong. With acceptance A, the incremental utility is A(C−βH). Unscored and agreeing rows contribute zero, including when B1 accepts every scored disagreement. The primary Study A statistic is the mean of recording-level utilities (each divided by all rows of that recording), not the utility per override. Recording harm is any accepted negative flip; it is not a plant-failure event. Report correction and negative-flip counts, actual coverage, utility and harm together.

The multinomial gate outcome order is neutral, correction, flip. The code uses clipped probabilities (ε=0.001), top-two margins, odds change, reliability flag, log1p pair event count and pair recording count. Standardization uses the gate training subset. Separate class, directed pair and structural/statistical block penalties are applied by scaling the corresponding columns; scikit-learn multinomial logistic regression uses C=1.0, max_iter=500, tol=0.001 and event weights. See `src/micore_fuse/gates.py`. The posterior-only B3 uses clipped fused probability of the proposed class minus β times that of the incumbent class; learned gate uses the estimated correction minus β times estimated flip probability. Study A top-rank acceptance is a batch quota (stable tie ordering); Study B transfers development numerical quantiles. These are different operational decisions.

## S2. Study A record

| Evidence | Repository location |
|---|---|
| Frozen protocol/amendments and dates | `docs/protocol.md`, `decisions.md` |
| Exact split and source inventories | `results/protocol/splits.json`, `data/manifests/` |
| Development pair eligibility and identity audits | `results/phase3/`, `experiments/phase3_chambers_audit.py`, `experiments/phase3_liuice_audit.py`, `experiments/identity_probe.py` |
| Penalties, common rate, classifier selection, comparator | `results/phase5/development_chambers.json`, `experiments/phase5_development.py` |
| Primary and secondary contrasts, permutation controls | `results/phase6/test_chambers_heldout.json`, `experiments/phase6_heldout.py` |
| Per-recording harm and utility | `results/phase6/harm_chambers.json`, `experiments/phase6_harm.py` |
| Learning curve and exploratory LiU-ICE shifts | `results/phase6/learning_curve_chambers.json`, `results/phase6/h5_liuice.json` |
| Late secondary analyses (Amendment 12) | `results/phase6/protocol_completion.json`, `experiments/phase6_protocol_completion.py` |

20 Chambers test recordings are the primary uncertainty units. No model, penalty or rate was retuned for this supplement; the added analyses are the post hoc check named below and the late secondary analyses of Amendment 12, which tune the non-selected logistic-regression family on its own development events only. Protocol items that were not carried out: latency and the RQ2 pair-level mixed model. Pooled development selection and all-development descriptor estimation mean the held-out pair is unseen to the final gate fit, not all model choices. The shared quota couples test recordings and the bootstrap conditions on realised assignments. The implementation omitted the additional test pair floor and ranked scores within the test batch; `experiments/phase6_protocol_sensitivity.py` (output `results/phase6/protocol_sensitivity_chambers.json`, D-079) repeats the analysis with each departure corrected, as a post hoc check. The LiU-ICE shift studies also rank within the test batch. Repeated with development-fixed thresholds, both exceed the 0.02 tolerance (deterioration 0.057 for magnitude, 0.038 for cycle), whereas both meet it as implemented (D-083). The interval crossing zero is neither evidence for superiority nor equivalence.

## S3. Study B record

| Evidence | Repository location |
|---|---|
| Development model decisions and threshold grid | `results/tep/development.json` |
| Original opened test counts | `results/tep/test.json` |
| Seed dependence audit | `results/tep/seed_audit.json`, `experiments/tep_seed_audit.py` |
| Seed-level retrospective calibration | `results/tep/seed_ltt.json` |

Each seed contributes an average of 18 binary class-run harm events. Test targets are 10%, 5%, and 2%, each with its own fixed-sequence family at δ=0.10. There is no joint 90% claim across all targets, gate variants, or studies. The 100-group calibration cohort can pass 10% and 5% but not 2% in the archived retrospective analysis. The all-incumbent fallback has zero incremental damage by construction; it is not evidence of nontrivial fusion. Only G1+ is used for the historical risk conclusion. The recorded G2 gate uses the wrong block, so its original descriptor comparison is not interpretable. Prefix identity establishes dependence within index groups but does not prove independent random states across groups or independent sampling between splits.

## S4. Four later notebook sensitivities

| Notebook | Archived aggregate directory | Evaluation/uncertainty unit |
|---|---|---|
| A | `results/paper1/tep_grouped_notebook_a/` | Five outer development folds of TEP seed groups |
| B | `results/paper1/notebook_b/` | 100 previously opened TEP test seed groups |
| C | `results/paper1/notebook_c/` | 20 reused Chambers test recordings, each of two block profiles |
| D | `results/paper1/notebook_d/` | 41 LiU-ICE historical recordings in out-of-fold evaluation |

Source notebooks and full original output archives are indexed under `results/paper1/full_evidence/`. Consolidated accuracy and utility tables: `results/paper1/consolidated_accuracy.csv` and `results/paper1/consolidated_utility_beta2.csv`. Audit: `results/paper1/consolidated_audit.json`. The 902,480 metric records are repeated policy/run results, not independent samples. Different actual coverage can occur at the same nominal development operating point. No pooling across studies, independent confirmation, or universal gate superiority is claimed.

### Operating-point visualisation (D-085/D-086)

The new figure shows every beta=2 configuration from the aggregate archive report, without selecting a test-optimal point. Coverage is the mean unit-level accepted-window fraction (all evaluated windows); the unit is a seed, with equal class-run contributions, in TEP and a recording in C/D. Harm is run harm averaged within seed, or any-flip recording harm, respectively. Plot panels keep B calibration distinct from selected test, C block profiles separate, and D out-of-fold recordings separate. Shapes show classifier family (oracle separately marked); colour shows harm. Coincident marks may overlap. The full multi-penalty tables and per-shard window/disagreement coverage denominators remain the authoritative point inventory. The thresholds and eligible sets may differ; the plot is descriptive, not a matched-estimand comparison or evidence of prospective safety.

## S5. Rebuild and verification

- From an isolated checkout, install `requirements-lock.txt`, set PYTHONPATH=src, and use `python -m experiments.verify_paper1_release` to verify the original notebook and archive digests and reconsolidate all four archives.
- Rebuild the manuscript figures using the existing preflight and second-review scripts; they compare data-derived metrics, not portable PDF bytes. For the fifth figure, run `python -m experiments.paper1_operating_points --output <new-absolute-directory-outside-repo>`, then `python -m experiments.figure_paper1_operating_points --aggregates <that-directory> --output research/amd_2026_12/submission/cep/paper1_operating_points.pdf`. The CI author-review ZIP contains all vector figures, including the generated one; no raw data or unit IDs are exported.
- Run `python -m experiments.paper1_raw_reproduction --receipt /tmp/micore-paper1-repro-receipt.json` to attempt selected physical-source historical checkpoints (provider availability required). A successful receipt is not a reproduction of all GPU/TEP fits.
- Every PDF/package must identify a producing Git commit. Source benchmark data are not included. LiU-ICE redistribution terms, independent all-fit reproduction and author approval remain open unless documented by a later receipt.

## S6. First independent raw checkpoint receipt

CI run 52465288152 verified 59 Chambers source files and one graph file, matched the full structure and identity-probe outputs, then failed the strict comparison at archived logistic-regression f0 macro-F1 0.4869569694184257 vs recomputed 0.4875535878876748. The selected HGB macro-F1s and disagreement count printed by the runner matched the archive; the first failure prevented comparison of the remaining fields and checkpoints. No tolerance was relaxed. See https://github.com/bnssaanirudh/MICoRe/actions/runs/52465288152. The follow-up runner reports each checkpoint even when another differs, restores all frozen input bytes between runs and leaves the strict test failed on any mismatch. Exact reproducibility is not established.

The follow-up job https://github.com/bnssaanirudh/MICoRe/actions/runs/52466378726 verified the additional 42 LiU-ICE files and exact split bytes. The full Chambers selected-family and all other non-provenance fields matched after isolating the non-selected LR block. LiU-ICE LR incumbent macro-F1 differed (0.26788638756254224 vs 0.2678262098483012); comparison of the job's printed full non-provenance JSON against the frozen audit showed exact match of the HGB block and all other fields. The phase6 harm script imports a provenance check for all three manifests, so its command failed because LiU-ICE was downloaded later. Corrected the runner ordering to download the necessary LiU-ICE bytes before the harm checkpoint. This command error is not a measured harm discrepancy. No failed strict metric is waived. 
`experiments/logreg_reproducibility.py` (output `results/phase3/logreg_reproducibility.json`, D-079) refits the non-selected family on the original machine without changing the mathematical problem. f0 macro-F1 at the selected C=10:

| Fit | Chambers | LiU-ICE |
|---|---:|---:|
| Archived (default tolerance 1e-4) | 0.486957 | 0.267886 |
| Linux CI rerun | 0.487554 | 0.267826 |
| Feature order reversed, default tolerance | 0.487506 | 0.267740 |
| Tolerance 1e-7, either feature order | 0.487610 | 0.267804 |

The default solver stops before full convergence, so rounding-level differences change a few predictions; a tighter tolerance removes the order dependence. This explains how differences of this size arise. It does not prove which platform component caused the CI difference. CI run 52474816499 of the same workflow gave a third pair of values (0.487085 and 0.267703), so the scores vary between CI runs too. In that run `results/phase6/harm_chambers.json` matched exactly; only the two logistic-regression blocks failed. The archived values are unchanged and no numerical tolerance was added. From 30 December 2026 (D-084) the workflow reports the metric values of this non-selected family separately, as a warning with both sets of values, however large the difference; its settings, the selected family and all other compared fields must still match or the job fails. A passing job therefore does not mean that the logistic-regression scores were reproduced exactly.
