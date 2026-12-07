> **Historical record (pre-V8, read-only).** This folder holds the repository as it stood on 3 December 2026, moved here unchanged on 7 December 2026 when the project was reorganised around the V8 proposal. All relative paths below and inside `index/*.json` resolve from this `history/` folder. Do not edit or rerun-and-overwrite anything here; new work lives at the repository root. `python3 history/tools/verify_v4b_results.py` still reproduces the nine saved V4B AP scores.

# MICoRe-FUSE

**Graph-Guided Multisource Residual Fusion for Causal Intervention Localization under Graph and Measurement Uncertainty**

Updated 3 December 2026. Maintainer: Badampudi Agasthya Anirudh, VIT Vellore, SCOPE.

MICoRe-FUSE studies whether graph-guided residuals from multiple measurement sources can identify the mechanism that changed, distinguish downstream effects, and expose failures under graph errors and distribution shift.

## Records in this update

- 24 recovered original notebooks, including the latest standalone V4A synthetic and V4B physical/external notebooks.
- V4 common and physical source modules under [code/v4](code/v4).
- Complete [V4B results ZIP](archives/MICoRe_FUSE_V4B_Results.zip), including predictions, paired features, logs, inventories, and gates.
- Complete text extractions of 12 manuscripts, supplements, and proposals under [documents/text](documents/text). Original PDF binaries remain pending.
- Research history and audits under [records](records).
- [Latest evidence](docs/LATEST_EVIDENCE.md), [research history](docs/RESEARCH_HISTORY.md), [roadmap](ROADMAP.md), [reproduction](docs/REPRODUCIBILITY.md), and [TARP integration](docs/TARP_INTEGRATION.md).
- Previous repository tree under [legacy/pre-fuse-2026-06-09](legacy/pre-fuse-2026-06-09), with Git history preserved.

**The full collection upload is incomplete.** Local recovery prepared 1,282 unique source files, including 85 notebooks and 47 archives. The source computer became unavailable during the large transfer. This update contains records recovered without that computer and the transferred V4B ZIP. See [publication status](index/PUBLICATION_STATUS.json) and [pending uploads](index/PENDING_UPLOADS.md).

## Latest results

| Study | Endpoint/scope | Result | Interpretation |
|---|---|---|---|
| FUSE prototype | Binary any-intervention detection | Joint AUPRC 0.9290; independent 0.9283 | Material covariance benefit not established |
| V3 N11 | Mechanism localization; 12 worlds | FUSE 0.6240 vs weak logistic 0.6188; delta 0.0052, 95% interval −0.0049 to 0.0157 | Superiority inconclusive |
| V4A | Synthetic localization; 32 primary worlds | V4_sparse 0.931843; matched filter 0.920946; diagonal sparse 0.864746 | Positive synthetic comparison under a different protocol |
| V4B | Physical assigned-condition ranking; within-experiment split | Full covariance 0.465933 vs early-fusion logistic 0.653190; 1,440 test rows | Negative transfer; independent-run validation false |

V4A reports 290/290 units complete, but its gate sets `paper_claims_allowed=false`. V4B reports 0/12 external worlds verified, PRONTO blocked, and `journal_ready=false`.

Before interruption, local checks reproduced 416 V4A primary AP scores and nine physical-pilot AP scores; checked 290 prediction hashes; parsed 85 notebooks; verified 47 ZIP CRCs and 1,282 source SHA-256 values. Training and bootstrap intervals were not rerun.

## Research objective

Isolate the incremental value of dependence-aware fusion under matched supervision, explain physical failure cases, and validate transfer using independent experimental runs. Information Fusion is a previously considered target, conditional on evidence and novelty; no readiness or acceptance is implied. Historical versions retain their original authorship/claim context.
