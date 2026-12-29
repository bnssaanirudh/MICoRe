# Paper 1: P0/P1 submission preflight — 28 December 2026

Review branch; not approved or submitted. Input snapshot: main
`86b832935b36819ac497653c20f8b991311cdfc4`. Study A (physical benchmarks)
and Study B (TEP seed-level harm) only; AMD sequential experiments are
reserved for Paper 2. The second author confirmed this separation today.
Akshat Agrawal first, Badampudi Agasthya Anirudh second; separate
corresponding author's identity, position, affiliation and contact pending.
No funding reported by the second author; confirmation by all authors
still required. Do not infer authorship or approval beyond this.

## P0: scientific checks and publication blockers

1. **TEP descriptor implementation mismatch.** In the actual producing
   commits for development (`23c5f8fe`), test (`d29a3214`), and seed
   calibration (`578b95d2`), `src/micore_fuse/gates.py` defines
   G1+ = (1,1,0,0), G2 = (1,1,1,0), and G2S = (1,1,0,1).
   Design block indices 2 and 3 are structural I and statistical D.
   The TEP runners set dI to zero, construct dD, but fit G2, not G2S.
   The G2 comparison and statistical-block placebo therefore do not
   evaluate the intended TEP statistical descriptor effect. The historical
   result equality is not scientific evidence against the descriptor.
   The candidate explicitly discloses this and retains G1+ only for
   calibration; do not replace historical scores or retune an opened test
   cohort. A corrected exploratory analysis, if approved, must be labelled
   post hoc; a confirmatory analysis requires a fresh independently audited
   cohort and frozen protocol. Review downstream TARP/README claims before
   release. The historical reproducibility checks D-064/D-065 do not
   establish correctness of the intended gate specification.

2. **Matched-rate implementation vs. protocol.** Study A held-out
   implementation uses retrospective label-free ranking of eligible
   disagreement scores (`accept_top` in gates.py; phase6_heldout.py).
   B3 scores by posterior contrast. At evaluation it selects the top
   round(rate * count), not a fixed development threshold. This is not a
   direct online threshold-transfer experiment. Retain measured results
   with explicit discrepancy and batch-access limitation, no post hoc fit.
   TEP seed LTT uses fixed development score quantiles separately.

3. **Read-only aggregate verification passed** via
   `python experiments/paper1_preflight.py`. 29 development and 20 test
   Chambers recordings disjoint in split metadata; 41 LiU-ICE recordings.
   Development audit totals: Chambers 10,515 disagreements = 7,341
   corrections + 1,370 flips + 1,804 neutral, 52 eligible pairs; LiU-ICE
   15,173 = 5,040 + 5,941 + 4,192, 10 eligible pairs. Primary held-out
   6,060 scored disagreements, 52 pairs and 20 recordings; utility
   arithmetic, flip counts, Clopper–Pearson intervals, contrast
   arithmetic, learning-curve/H2 and LiU-ICE shift checks agree. This
   addresses part of gates A/B; raw-record leakage review and human
   coauthor cross-check remain open. Previous full clone reruns are
   documented in D-064/065, not independently repeated in this session.

4. **Seed calibration:** reproduced all three G1+ implemented
   Hoeffding–Bentkus p-value sequences and fixed-sequence stopping points
   from frozen aggregate losses. 100 calibration and 100 test groups;
   at alpha=.10: 30% nominal eligible, 72/1800 harmed, 4.0%
   [2.5, 6.3]; alpha=.05: 15% nominal, 38/1800, 2.1% [0.8, 4.4];
   alpha=.02: no certified threshold. Intervals are seed bootstrap,
   not certificate confidence bounds. Corrected 10% CI upper endpoint
   from G2's 6.4% to G1+'s 6.3%. Prefix audit shows within-index grouping
   (500 distinct hashes in each file, 21 classes per group), not universal
   generator independence. Certificate conditional on i.i.d. seed groups
   and applicable only to the balanced simulator mix; target-wise,
   not simultaneous. Independent review of the sampling design remains.

5. No change to frozen protocol, historical results, datasets, model
   code, or checksum-locked AMD report. No new model run, GPU budget,
   test-label reuse or new claims. Issue #5 author approval remains open.

## P1: journal and manuscript

- Reviewed live official Control Engineering Practice author guide:
  https://www.sciencedirect.com/journal/control-engineering-practice/publish/guide-for-authors
  (28 Dec). Double-column LaTeX candidate, 20-page maximum, abstract
  <=250 words, 1–6 keywords, 3–5 highlights of <=85 characters; AI use
  disclosure if applicable. Draft adjusted, actual Elsevier build and
  all-page inspection still required (local TeX lacks class/packages).
- Three vector PDFs generated exclusively from frozen evidence:
  contrast forest, paired recording-harm/utility panels, G1+ calibration
  plot. Standalone script uses current environment matplotlib 3.10.8 and
  scipy 1.17.0; rebuild and inspect under repository lock before release.
- Source checks: Causal Chambers site identifies CC BY 4.0 data
  (https://causalchamber.org/). LiU-ICE organizer provides data and
  citation guidance; no verified explicit redistribution licence in
  accessible source. TEP Dataverse record requires JS, prior licence
  review recorded D-019/D-043; terms confirmed as a public-domain dedication (D-080).
  Raw data excluded. No new permissions assumed.
- The already cited related-work material was narrowed where needed.
  Five sign-in-wall papers (KG-EIGNN, IPIGN, Khan et al., Palmer & Bollas,
  Awasthi et al.) remain uncited pending full-text review. Complete
  citation-to-claim audit and provider licence checks still required.
- Complete corresponding-author information, affiliations, CRediT,
  conflict statement, funding confirmation, ethics applicability,
  acknowledgements and AI-use disclosure with all authors. Archive
  versioned release/DOI at submission; do not publicly publish raw data.
- Author approval of manuscript/limitations and proposal addendum remains
  required; no agreement inferred on specific proposal drops 11.2/11.3.
