# Text extraction: MICoRe_KG_Supplementary_Diagnostics_Agasthya_Anirudh_Badampudi.pdf

Source ID: libfile_ae7f4c0caa208191be5bf7fdd93698cb. Complete returned PDF text extraction. This is not the original PDF byte stream; figures, layout and mathematical formatting may differ. Historical claims retain their original version context. Original binary availability is recorded in index/MISSING_SOURCE_BYTES.csv.

<PARSED TEXT FOR PAGE: 1 / 3>
Supplementary Diagnostics for MICoRe-KG
Agasthya Anirudh Badampudi1∗
1Vellore Institute of Technology, Vellore, Tamil Nadu, India
∗Corresponding author: badampudi.agasthya2023@vitstudent.ac.in
1 Purpose
This supplement records the diagnostics that were intentionally separated from the strongest
manuscript claims after the ten-seed publication-scale audit. Its purpose is reproducibility and
claim discipline rather than adding new headline results.
2 Seed-wise MICoRe-KG results
Seed MCC AUPRC Non-anchor AUPRC IRA ECE
11 .906 .581 .556 .589 .225
23 .914 .926 .877 .926 .106
37 .751 .741 .582 .817 .198
41 .712 .313 .330 .352 .312
53 .793 .483 .504 .583 .238
67 .751 .512 .635 .539 .321
79 .781 .233 .227 .207 .434
83 .787 .447 .410 .607 .407
97 .915 .592 .593 .609 .098
101 .802 .758 .751 .792 .253
The mean AUPRC is 0.559 with standard deviation 0.210. The wide dispersion is a central empirical
limitation and motivates reporting seed-wise values rather than only aggregate bars.
3 Primary paired tests
For the pre-specified primary endpoint, support AUPRC, one-sided paired Wilcoxon tests across
ten matched seeds yield p = 0.004883 versus ControlAE, p = 0.018555 versus VAE, p = 0.000977
versus iVAE, and p = 0.004883 versus residual surprise. Holm-adjusted values are 0.0146, 0.0186,
0.0039, and 0.0146, respectively.
4 Heavy-tailed residual diagnostic
Across ten seeds, Gaussian CIR reaches mean AUPRC 0.666 whereas adaptive R-CIR reaches 0.681.
The paired two-sided Wilcoxon result is not significant (p ≈ 0.131). Mean IRA changes from 0.748
to 0.743. More importantly, Brier score worsens from 0.205 to 0.283 (p ≈ 0.020). R-CIR is therefore
an optional robustness variant, not the default model.
1
<PARSED TEXT FOR PAGE: 2 / 3>
5 Support-size study
Support samples AUPRC AUROC IRA Strength corr.
8 .575 .789 .570 .642
16 .584 .808 .602 .708
32 .596 .829 .621 .724
64 .592 .832 .614 .728
128 .587 .830 .603 .730
Because non-anchor observations were available during unsupervised representation updates, these
values should not be called few-shot adaptation to unseen environments. They measure sensitivity
of post-hoc CIR fitting to support-set size within already observed non-anchor regimes.
6 Sample-size diagnostic
Mean support AUPRC is 0.911 at 200 samples/environment, 0.912 at 500, 0.710 at 1000, and
0.559 at 1600. This non-monotonic pattern should not be interpreted as a statistical learning
curve. It indicates that the current optimization/evaluation stack is sensitive to scale and must be
re-evaluated with independent train/validation/test samples and frozen model-selection rules.
7 Graph-knowledge perturbation diagnostic
With four latent variables, only six lower-triangular edge positions are eligible for flipping. Thus
requested percentages quantize as follows: 0% and 5% produce zero disagreements; 10% and 20%
produce one disagreement; 30% produces two disagreements. Mean AUPRC increases from 0.559
to 0.628 and 0.688 for 0, 1, and 2 disagreements, respectively. This unexpected result invalidates
any claim of monotonic robustness. The final study should use at least 8–10 variables and multiple
independent deletion/addition patterns.
8 Counterfactual diagnostic
After evaluation-only latent alignment, the paired no-intervention latent RMSE falls from 0.458 ±
0.103 to 0.194 ± 0.022 after residual effect removal, a 55.7% ± 10.6% reduction. Observation-space
RMSE falls from 0.0533 ± 0.0064 to 0.0340 ± 0.0036, a 35.7% ± 8.6% reduction. This experiment is
scientifically encouraging but is not a deployment claim because alignment to true synthetic latents
is performed before residual inference.
9 Anchor diagnostics
Mean anchor assignment accuracy is 0.925. Nine seeds recover all four anchor assignments; seed 67
recovers one. The minimum anchor assignment margin has exploratory Pearson correlation r ≈ 0.65
with AUPRC (p ≈ 0.040), whereas ADI and mean margin do not show a significant relation. This
result is hypothesis-generating because n = 10.
2
<PARSED TEXT FOR PAGE: 3 / 3>
10 Exact final validation protocol
The final confirmatory experiment should: (1) generate independent train, validation, and test
samples from the same SCM world; (2) train only on control and anchor training regimes; (3)
infer residuals and CIR scores entirely in learned coordinates; (4) use ground-truth Z only after
predictions are complete, for synthetic metric alignment; (5) expose new regimes only through a
small support set after the encoder is frozen; (6) use a higher-dimensional graph with replicated
deletion/addition corruption; and (7) add Sachs real-data validation. No architecture change should
be made after the final test set is opened.
3

