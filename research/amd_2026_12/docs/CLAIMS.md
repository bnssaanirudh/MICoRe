# Claim register — AMD V6

Protected evaluation (equal weighting across 12 configurations and five conditions, budget five): clean 47.25%, drift-trained 76.49%, route 77.19%. Under drift: 25.87%, 75.21%, 73.47%. On clean data: 89.80%, 82.49%, 88.00%. See tables/protected_summary.csv. Protected comparisons are against clean and drift-trained models, not the matched robust control. Routing restores clean performance, but has only a modest overall gain and is not universally better under corruption.

Exploratory matched controls: temporal recurrence is beneficial; explicit paid cache and multi-query planning have near-null incremental benefit. Drift augmentation beats the equally trained robust control on drift but sacrifices other conditions. Physical sequence effects are mixed; unusually high hydraulic-valve scores require leakage verification. Graph advantage and joint reliability certificate are not established.

The earlier frozen V8 physics-gate near-null finding is unchanged. The separate TEP run-harm certificate was re-analysed with simulator seeds as the independent unit (D-050, D-051): certified at α = 0.10 and 0.05, not at 0.02. Do not equate the AMD joint detection/revision mechanism with that certificate. The new campaigns are not independent experiments merely because jobs are separate. Numeric group bootstrap intervals are descriptive, with cross-fault simulator seed independence uncertified. Equal condition weighting is an evaluation convention, not a deployment prevalence estimate.

## Before submission
Verify raw traces and model checkpoints against full manifests; reconcile split and feature protocols, especially hydraulic labels and recording groups; check data redistribution terms; generate tables from source metrics; record software/hardware environment and credit disclosure; complete author review.
