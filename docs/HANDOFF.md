# Handoff: where the project stands and what to do next

Updated 30 December 2026. This is the first file to read. Task record: [tasklist.md](../tasklist.md). Reasons: [decisions.md](../decisions.md).

## In one minute

- **Paper 1** (Control Engineering Practice) is drafted and builds in CI. It is on **draft PR 7**, branch `paper1/preflight-2026-12-28`. Nothing is merged or submitted.
- **Main result:** the physics-informed gate does not beat its comparator. That is unchanged by every check so far, and the paper reports it as a null result.
- **What still blocks submission is mostly people, not code:** both authors reading the PDF, the declarations, and permission for the LiU-ICE derived data.
- **The competition entry (due 29 April 2027) has not really started.** There is only a provisional adapter.

## What the results say

| Question | Answer | Source |
|---|---|---|
| Does physics help the gate on unseen fault pairs? (Chambers, primary) | Not shown: G3 − G1+ = +0.00135 [−0.00075, +0.00480] | `results/phase6/test_chambers_heldout.json` |
| Does a simple rule do as well? | Yes, better: G3 − B3 = −0.0073 [−0.0182, −0.0005] | same |
| Does gating reduce harm? (Chambers, 20 recordings) | Yes, but how much depends on the acceptance rule: 4 harmed at the matched rate, 6–8 with thresholds fixed on development data, 11 when always fusing | `results/phase6/protocol_sensitivity_chambers.json` |
| Can run harm be bounded on Tennessee Eastman? | Retrospective, conditional pass at 10 % and 5 %; 2 % cannot pass with 100 seeds (114 needed) | `results/tep/seed_ltt.json` |
| Do descriptors help on Tennessee Eastman? | Never tested: that gate used an all-zero block. Claim withdrawn | D-080 |
| Does the gate hold up when conditions change? (LiU-ICE, exploratory) | Only if the test batch is ranked. With fixed thresholds both shift tests fail the 0.02 tolerance (0.057 and 0.038) | `results/phase6/protocol_completion.json` |
| Is the null specific to one classifier? | No. It repeats with logistic regression, though that family has too few pairs (27, 30 needed) | same |
| Are the LiU-ICE classifiers good detectors? | No. They raise a false alarm on 47 % of fault-free windows in grouped folds; no gate changes that | same |

## What happened since 23 December

1. **Preflight and second review (28 Dec, D-066 to D-070).** Found the all-zero TEP block, the missing test-pair floor, and the batch-ranked thresholds.
2. **Notebooks A–D (28–29 Dec, D-071 to D-074).** Four retrospective sensitivity studies archived, checked and added to the paper.
3. **Raw-data rerun in CI (29 Dec, D-075 to D-078).** Everything matches except the logistic-regression family.
4. **Fixes and full audit (29 Dec, D-079, D-080).** Old TEP claim withdrawn everywhere; effect of the missing floor and thresholds measured; logistic-regression cause found (the solver stops slightly early).
5. **Your accelerated plan (29 Dec, D-081).** Archive-only check added; P1–P4 still open.
6. **Never-run protocol analyses completed (29 Dec, D-082, D-083).** Rules fixed first in Protocol Amendment 12, then run once. This **corrected a claim**: the paper said both LiU-ICE shift tests pass, and it now says they pass only with batch ranking.
7. **Raw-data CI job separated (30 Dec, D-084).** Logistic-regression scores are a warning; anything else still fails.

8. **Archive-only P1/P2 tables (30 Dec, D-085).** CI regenerated and compared the entire A–D archive report twice, with 5,284 configuration summaries and 11,860 coverage rows. All 186 unit tests passed. See [operating-point review](PAPER1_OPERATING_POINTS_2026-12-30.md) and [evidence run](https://github.com/bnssaanirudh/MICoRe/actions/runs/52713826211). Author interpretation, figure/PDF review and any manuscript integration remain open; no thresholds, claims or frozen evidence changed.

9. **Scope response and visual review (30 Dec, D-086).** Anirudh supports retaining both harm estimates, the exploratory LiU-ICE limitations, documented LR-only warnings, and deferring timing and synthetic experiments from Paper 1. D-084 and the synthetic scope reduction are agreed. Joint wording, timing, RQ2 and declarations remain open. A six-panel beta=2 operating-point figure (1,316 configurations) is integrated into the successful 12-page candidate build: [author-review package and page renders](https://github.com/bnssaanirudh/MICoRe/actions/runs/52716444300). Evidence CI 52716444323 and 191 unit tests passed. Human PDF inspection and the 1.90001 pt class/output layout warning remain open. The data-rights request is drafted, not sent. Selected raw-data CI run 52713826230 passed with the recorded LR warnings.

## Decisions that are still open

| # | Decision | Who | Recommendation |
|---|---|---|---|
| 1 | Which harm number leads the abstract: 4/20 (matched rate) or 6–8/20 (development-fixed)? It now gives both. | Akshat to review; Anirudh supports both | Keep both; fixed thresholds are only a retrospective transfer check. |
| 2 | Raw-data CI policy (D-084/D-086) | Both agreed | Document non-selected LR metric warnings; every other discrepancy remains a failure. |
| 3 | RQ2 mixed model (11.2) and proposal addendum | Anirudh | Explicitly confirm the RQ2 drop; synthetic leftovers (11.3) deferred by both (D-062/D-086). |
| 4 | Timing and sensor-fault tests (your P3)? | Akshat to review; Anirudh supports deferral | Skip for this paper unless a reviewer asks. If run, agree the protocol first. |
| 5 | LiU-ICE derived files are already public on the PR branch, but the organisers state no sharing terms. Keep or remove? | Both | Ask the organisers now; decide on their answer. |
| 6 | Does the paper's LiU-ICE part stay, now that the shift tests fail with fixed thresholds? | Akshat to review; Anirudh supports retention | Keep it, as an honest exploratory limit. |
| 7 | Corresponding author, affiliations, CRediT roles, funding, competing interests | Both | Needed before submission. |
| 8 | AI-use statement names only ChatGPT | Both | Each author lists every AI tool they used; the journal needs all of them. |

## What to do next

**Anirudh**
1. Pull this branch. Read this file, then D-079 to D-084.
2. Read the paper PDF from the latest `manuscript` CI job, every page. Check above all the harm paragraph and Table `tab:floor`, and the new secondary analyses.
3. Resolve the remaining RQ2 decision and proposal addendum; confirm data-rights response with Akshat. The D-086 scope response is recorded.
4. Inspect the D-085 aggregate harm–utility–coverage tables from the A–D archives and decide whether to integrate visual summaries into the paper.
5. Read the five papers behind sign-in walls (KG-EIGNN, IPIGN, Khan et al., Palmer & Bollas, Awasthi et al.) before any is cited.
6. Cross-check gates A and B (task 3.4), the check you own.
7. Once decision 3 is made, approve the proposal addendum (`proposal/V8_2_revision_addendum_draft.md`) so task 9.1 can edit the proposal.

**Akshat**
1. Read the same PDF and answer decisions 1, 4, 5 and 6.
2. Email the LiU-ICE organisers about sharing derived data, and register interest in the competition (draft text in [competition/README.md](../competition/README.md)).
3. Re-read the TEP terms on the Dataverse page in a browser. Automated access is blocked.
4. Check the live Control Engineering Practice guide for authors in a browser (it blocks automated access).
5. Ask the guide for the TARP report format and review date (task 0.4).

**Then, together:** declarations, final read, sign-off in issue 5, merge PR 7, archive release with a DOI, submit.

**After that:** competition phase 7 (organisers' evaluator, a trained model, Docker run, two-page description). The first technical problem there is the false-alarm rate: only three nominal recordings exist, so detection needs its own design.

## Rules that are easy to break

- Results files are never edited by hand, and frozen ones are not regenerated. New analyses get a protocol amendment **committed before** they run.
- Paper evidence comes only from published datasets.
- No tool attribution or co-author trailers in commits or pull requests ([AGENTS.md](../AGENTS.md)).
- No merge and no submission until both authors approve.

## Checks before you push

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python -m experiments.verify_paper1_release
```

```bash
.venv/bin/python research/amd_2026_12/scripts/validate_public_bundle.py
```

In CI, all five jobs should be green. `reproduce` shows warnings for the logistic-regression scores (D-084); if it is red, something else changed and needs a look.
