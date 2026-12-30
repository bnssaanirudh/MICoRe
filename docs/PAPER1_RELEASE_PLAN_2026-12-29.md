# Paper 1 release gates and journal selection — 29 December 2026

Author review only. Baseline: `434ab0c9f9ab36ee852e390c5edf6df8989c77c1` (draft PR #7). No submission, merge, fresh model fitting, protocol changes or protected retuning authorized.

## Journal selection

**Recommended first submission: Control Engineering Practice (Elsevier/IFAC).** Its scope values practical automation applications, reproducible experimental comparisons, and analysis of design/implementation failures. It includes sensor fusion and fault diagnosis. Our documented near-null result, harm/utility trade-off, and grouped risk audit fit better than a new-AI-superiority story. A major review risk is that the retrospective ranking is not an online controller and prospective risk validation is unavailable; do not imply deployment.

| Journal | Publisher-listed impact factor / CiteScore | Fit and decision |
|---|---|---|
| Control Engineering Practice | 5.3 / 9.1 | First choice; physical testbeds, application, practical failure analysis |
| Engineering Applications of Artificial Intelligence | 9.0 / 11.7 | Conditional second option; requires clearly novel AI and practical validation; inconsistent descriptor advantage weakens fit |
| Journal of Process Control | 4.4 / 7.8 | Only if narrowed to process monitoring; official scope excludes engine/robotics work without clear process-control relevance |
| Measurement | 6.1 / 10.2 | Conditional; sensor fusion is relevant, but measurement-science novelty must be central |
| Reliability Engineering & System Safety | 13.7 / 21.9 | Stretch; prospective evidence or substantive system reliability link would be needed; retrospective diagnosis harm is not plant safety |

Official references checked 29 Dec:
- https://www.sciencedirect.com/journal/control-engineering-practice
- https://www.sciencedirect.com/journal/control-engineering-practice/publish/guide-for-authors
- https://www.sciencedirect.com/journal/engineering-applications-of-artificial-intelligence
- https://www.sciencedirect.com/journal/journal-of-process-control
- https://www.sciencedirect.com/journal/measurement
- https://www.sciencedirect.com/journal/reliability-engineering-and-system-safety

CEP requires LaTeX, double column, maximum 20 pages, abstract <=250 words, 1–6 keywords, 3–5 highlights <=85 characters each. Graphical abstract encouraged, not required; check publisher artwork/AI policy. Publisher currently lists subscription publication with no author publication fee and optional OA APC USD 3,070 excluding tax. Listed turnaround figures (2 days first decision, 62 days reviewed decision, 149 days acceptance) are reported journal statistics, not guarantees. No quartile or indexing category asserted without current category-specific verification. Recheck before actual submission.

Direct precedent: Jung et al., *Control Engineering Practice* 164 (2025), 106427, https://doi.org/10.1016/j.conengprac.2025.106427, describes an engine diagnostic benchmark and six comparative solutions. Full-text open copy: https://www.diva-portal.org/smash/get/diva2%3A1988436/FULLTEXT01.pdf. This is relevant scope evidence, not a claim that our retrospective experiment is equivalent to official competition evaluation.

## Verification and handoff

1. Run `python -m experiments.verify_paper1_release` from a clean checkout with the repository lock. It checks source notebook bytes, original archive digests, member counts and separately archived figure bytes, verifies the original A split/receipt, reconsolidates the four archives in a temporary directory, compares all rebuilt compact outputs, and verifies 902,480 repeated metric rows. A/B notebook code identifiers are linked to supplied evidence; C/D source files lack an embedded executing-notebook hash. Never imply that hash checking proves model execution or sampling independence.
2. Run original `paper1_preflight.py` and `paper1_second_review.py`, rebuild four vector figures in an isolated checkout using the lock, and inspect them. Figure bytes are not expected to be portable across rendering toolchains; comparison uses data values, not byte equality of regenerated PDFs.
3. Inspect new CI logs and download exact compiled candidate and build log. Previous PR #7 head compiled to 10 pages in run https://github.com/bnssaanirudh/MICoRe/actions/runs/52458399461; the earlier local-build failure is not the current CI state. Final revised build and all-page author inspection remain pending.
4. Raw-data cross-check: verify provider bytes against data/manifests, re-run independently on CPU without tuning for selected historical checkpoints and splits; compare output counts and metrics. Preserve frozen outputs. Fresh seed sampling provenance and a new frozen design are required only to make a prospective claim; do not reuse exposed cohorts as confirmation.
5. Citation/license checks: Causal Chambers provider explicitly declares CC BY 4.0 (https://www.causalchamber.ai/get_started.html and https://github.com/juangamella/causal-chamber). LiU-ICE organizer makes training data accessible and requests citation (https://vehsys.gitlab-pages.liu.se/diagnostic_competition/); redistribution terms remain unconfirmed. TEP dataset DOI https://doi.org/10.7910/DVN/6C3JR1; its own terms are a public-domain dedication, read through the Dataverse API on 11 Dec 2026 (D-043, D-080); the site now blocks automated access, so authors re-read them in a browser before submission. Keep source data excluded and review derived bundle rights. Check remaining bibliography against primary sources and delete any unsupported claim rather than adding unread citations.
6. Complete author-signed affiliations, corresponding author eligibility/identity/contact, CRediT, conflicts, funding/compute, ethics applicability, AI disclosure, and source/artwork permissions. Do not infer authorship or agreement from earlier scope approval. Author-reviewed data-derived plots only; graphical abstract optional and subject to publisher AI artwork policy.
7. Final external review: verify figures, equations, table references, conditional claims, cross-benchmark estimands, and manuscript length. Finalize an archive version and DOI and cover letter after author approval. No automatic submission.

## Status
- [x] Existing frozen Study A/B and A–D archive integration; historical integrity audit per D-071/072.
- [x] Publisher scope and CEP requirements rechecked; first-target recommendation documented.
- [x] Full dedicated release validator passed in CI: four original archives, four notebook byte receipts and 38 regenerated compact files; 902,480 metric rows. 165/165 unit tests passed, and all four vector figures regenerated without changing frozen results.
- [~] Candidate source clarified; author-review cover letter drafted; revised Elsevier candidate compiled to 10 pages in CI; font substitutions and a 2.22pt overfull box identified, so use pdfLaTeX for the journal build and recheck. Final PDF visual review still pending.
- [ ] Independent raw-data reproduction, execution provenance limitations, data rights and full citation audit.
- [ ] Authors approve review candidate and declarations; gate E, versioned release and DOI.
- [ ] Submit only after explicit approval.

## Verified CI receipt (commit 2231619dd98fe6a0043ec817e918be3402f70420)
- Evidence rebuild and figures: https://github.com/bnssaanirudh/MICoRe/actions/runs/52463140448 (success, 38 rebuilt summaries; four archived notebooks/ZIPs). Figures artifact `paper1-regenerated-figures`.
- Unit tests: https://github.com/bnssaanirudh/MICoRe/actions/runs/52463140426 (165 tests, 3 warnings).
- Actual Elsevier PDF and AMD report: https://github.com/bnssaanirudh/MICoRe/actions/runs/52463140385 (success, 10-page CEP PDF, `paper1-cep-author-review` artifact). XE-LaTeX logs show font substitutions and a 2.22pt overfull box, so change the journal-only compiler to PDF-LaTeX with T1 encoding; the next CI receipt must be checked. The 58-page AMD build remains XeLaTeX. Local download from artifact storage failed DNS; no claim of page-by-page visual review.
- The first candidate and evidence artifacts are tied to the producing commit above. Rebuild from the latest commit before release.

## Additional citation checks (metadata and claim scope; not all full texts)
| References | Primary-source or author-hosted verification | Claim boundary |
|---|---|---|
| 1 | https://doi.org/10.1016/j.automatica.2013.02.045 | KL-based stochastic diagnosability, not empirical proof of our gate |
| 2 | https://doi.org/10.1016/j.automatica.2008.08.013 | Sensor placement to meet detectability/isolation requirements |
| 3 | https://www.diva-portal.org/smash/get/diva2%3A806672/FULLTEXT01.pdf | Sensor selection under uncertain diagnosis performance |
| 4 | https://doi.org/10.1016/j.ifacol.2017.08.504 | Structural diagnosability toolbox and automotive example |
| 9 | https://proceedings.mlr.press/v119/mozannar20b.html | Learning to defer to an expert, not sensor-specific calibration |
| 12 | https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html | Expected monotone-loss risk control, not a claim that our simulator satisfies assumptions |
| 19 | https://cdn.aaai.org/ojs/4287/4287-13-7341-1-10-20190706.pdf | Sequential acquisition with feature costs |
| 25 | https://www.diva-portal.org/smash/get/diva2%3A1988436/FULLTEXT01.pdf | Engine diagnosis comparison under incomplete model information |
 
Earlier reviews cover additional citations. Ref 22 publisher DOI was inaccessible and the full paper was not reviewed here; retain only bibliographic dataset context until final source inspection. Do not infer completion of the comprehensive claim audit.

## Selected physical raw-data reproduction (D-075)

Run from a clean clone (Python 3.12 with `requirements-lock.txt` installed):
```bash
PYTHONPATH=src python -m experiments.paper1_raw_reproduction --receipt /tmp/micore-paper1-repro-receipt.json
```
Choose a new receipt path outside the source checkout. The runner makes a disposable detached worktree, verifies provider bytes and extracted file inventories against committed manifests, repopulates six original Study A outputs using the existing runners, and compares all comparison fields (integer counts and ordered split IDs exact, only float roundoff at 1e-12 permitted; locked split bytes exact). It captures the producing commit, hashes, stages and any failure; deletes the disposable worktree; does not overwrite or export raw data or frozen evidence. The dedicated CI run uploads only the audit receipt. Source bytes and historic settings are unchanged. Do not treat this selected CPU rerun as a new cohort, prospective validation, or reproduction of all TEP/GPU fits. The TEP raw conversion/seed audit remains separate. Remote execution pending.

## D-076: Editorial supplement and reproduction discrepancy

The first raw-data job (https://github.com/bnssaanirudh/MICoRe/actions/runs/52465288152) failed strict reproduction, despite exact 59-file Chambers inventory/graph hashes, structural signatures, identity probe, and matching selected-HGB printed summaries. Non-selected LR incumbent macro-F1 was 0.4869569694184257 archived vs 0.4875535878876748 independently recomputed. Historical exact match is **not** established. Preserve the mismatch and source commit; no tolerance or frozen result changed. Later checks run independently, restoring original checkpoint bytes between runs. The complete TEP/GPU execution remains outside this check.

CEP manuscript now explicitly gives implemented features, score, recording-weighted utility, seed loss and sequential testing rule. Author-review supplement, claim-level citation/rights ledger (all 24 cited keys; LiU-ICE redistribution terms unresolved; TEP resolved in D-080) and simulated referee report are in `research/amd_2026_12/submission/cep/`. CI builds the standalone source+four vector figures in a temporary directory, checks abstract/keyword/highlight/page limits, exports PDF/LaTeX ZIP, hashes and page renders. A human visual review and author approval remain pending; the previous 1.90001pt class/output overfull warning was not suppressed and is recorded in the package manifest if still present.

## D-077: Figure visual inspection

Opened and rendered all four committed vector figure PDFs at 130 dpi. The expanded sensitivity figure's upper-right legend obscured an RF bar; moved it to a single shared legend below the panels and verified the regenerated PDF at 150 dpi from the unchanged consolidated CSVs. Local renderer matplotlib 3.10.6 / pandas 2.3.0; locked CI rebuild is required. No metric, axis definition or frozen result changed. Other three standalone plots showed no visible overlap or clipping. This is figure review, not page-by-page PDF inspection.

## D-078: Follow-up raw receipt and audit-order correction

Follow-up job https://github.com/bnssaanirudh/MICoRe/actions/runs/52466378726 matched all source files (59 Chambers, 1 graph, 42 LiU-ICE), structure, identity, split bytes, Chambers selected HGB plus other fields, and LiU-ICE selected HGB plus all other fields (direct comparison of printed JSON). Both non-selected LR blocks differed; the first differences in incumbent macro-F1 were 0.4869569694184257 vs 0.4875535878876748 (Chambers), 0.26788638756254224 vs 0.2678262098483012 (LiU-ICE). Strict comparison remains red. Harm command failed before fitting because it imports the LiU-ICE provenance check; move it after the LiU-ICE download. No tolerance/model/result changes. Report the exact receipt, not an inference that the full pipeline reproduced. Latest previous package run https://github.com/bnssaanirudh/MICoRe/actions/runs/52466693230 succeeded (10 pages, 240 abstract words, 6 keywords, 5 highlights within 85 chars); 1.90001pt class output warning remains. All-page human inspection pending.
