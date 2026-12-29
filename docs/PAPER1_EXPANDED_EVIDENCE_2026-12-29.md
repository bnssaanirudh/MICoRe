# Paper 1 expanded evidence — author-review integration (29 December 2026)

## Disposition
All four supplementary historical notebook runs (A–D) are complete. They supplement, not supersede, frozen Studies A/B. Keep the AMD sequential/acquisition/corruption work separate. No previously exposed cohort is promoted to prospective confirmation.

### Artifact audit
- A: 20/20 shards, 92 manifest hashes, 558,000 metric rows; 50 development seed groups.
- B: 80 grid points, 240 recomputed calibration tests, 24 recomputed selection decisions, 14 manifest hashes, 187,200 metric rows; 100 calibration and 100 evaluation seed groups.
- C: 8/8 shards, 50 manifest hashes, 68,800 metric rows; same 20 strong recordings for two historical block profiles.
- D: 20/20 shards, 113 manifest hashes, 88,480 metric rows; 41 evaluation recordings once per classifier across five outer folds.
- Total: 902,480 result rows; repeated policy/run records, not independent observations. ZIP CRC, manifests, shard receipts, partition membership and relevant utility identities passed. Audit does not independently reproduce source extraction, fitted models or actual execution chronology.

Source notebooks are archived in notebooks/paper1/. A and B embedded code identifiers match the supplied evidence provenance; C/D have no embedded source hash and are the supplied prepared notebook versions, not cryptographically attested executing files. Full original experiment-output archives and individual figures are now committed in `results/paper1/full_evidence/`, with the original ZIP SHA-256 digests verified against `results/paper1/consolidated_audit.json`. No source benchmark data are redistributed. B exact threshold/calibration/selected summaries and C/D exact classifier tables, split receipts and derived beta=2 tables are committed. All endpoint values in the expanded manuscript section trace to these tables or the existing A records. Regenerate from the original four archives with experiments/consolidate_paper1_notebooks.py; regenerate the figure with experiments/figure_paper1_expanded.py.

### Scientific conclusion
Three benchmarks show heterogeneous accuracy changes. C structural utility versus shuffled placebo differs by only 0.0075 percentage points across the matched profiles; Gcombined versus G1+ differs by 0.0206 pp, whereas B3 is stronger on average. In D, G2S produces negative utility at the matched nominal rate for three of four classifier families; the incumbent no-override policy is zero. B primary G1+ 5% target passes the historical conditional calibration test and exhibits 15/1800 harmed class runs (0.833%); 2% cannot pass with 100 groups. No universal superiority or safety guarantee.

### Open submission gates
- Independent reproduction from raw data and fresh, independently qualified cohorts if making prospective claims; existing evidence supports retrospective findings only.
- Both named authors must approve the new text; corresponding author identity, position, affiliation and contact, CRediT roles, funding confirmation, competing interests, ethics applicability, data licence and archival/DOI details remain open.
- Verify actual Elsevier class build and current journal guide, full citation-to-claim and licence review, final language/similarity and submission checks. Do not invent author approval or submit automatically.

Static manuscript checks passed (23 cited bibliography keys, 9 cross-reference keys, all referenced figures available). Full PDF build was attempted with both pdfLaTeX and cached Tectonic, but the installed environment lacks the required LaTeX format/class resources; the revised Elsevier manuscript remains source-only pending an actual build.
