# Pre-submission evidence and bibliography audit — 15 December 2026

## Verified computational checks

[GitHub Actions run 49457708458](https://github.com/bnssaanirudh/MICoRe/actions/runs/49457708458) completed both jobs successfully. The corrected XeLaTeX build produced 58 pages. No unresolved citations, references, overfull boxes or missing characters were detected by the CI log check. The public evidence job reproduced 137 asset checksums after reconstruction, 1,873 V6 jobs, 360 protected combinations, 18,000 numeric-group records, 3,038 unchanged exploratory files, 108 contrasts and nine expanded tables. This is public evidence reproduction, not independent model-training replication.

## Source-level leakage audit

- Causal Chambers: the archived FAST data loader selects nine measured channels, uses timestamp only to sort, derives target from recording name only for labels, and partitions using the original 29 development/20 strongest-strength test recordings. V6 checks disjoint group IDs before training. Shared hardware/drift and graph-design information remain limitations.
- LiU-ICE: the loader uses eight named measurements only, uses fault onset for labels, discards transition windows, partitions WLTP versus FTP recordings and excludes absent leak class. The V6 inventory contains 20 fitting and 19 held-out recordings; overlapping causal windows within a recording are not independent samples. The shift is not a blind external competition test.
- Hydraulic: V5 excludes profile, stability flag and virtual CE/CP/SE channels, retains 14 physical channels, reduces each cycle to 60 time bins, and groups consecutive identical four-component profiles. The group split is deterministic, with class coverage checked in both folds. V6 rejects group overlap and fits normalization only on the fitting arrays. A block split can still share condition combinations and nearby cycles across sets; the high valve score requires qualification. The new `scripts/audit_physical_sources.py` reconstructs the original loader from the hash-verified UCI archive, tests exact duplicates and reports profile overlap and a label-only co-condition diagnostic. It is post-hoc and not a new model comparison. Raw Causal Chambers/LiU-ICE duplicate detection and fresh condition-holdout inference require raw sources and private weights.
- TEP: V6 config and dense loader separate fit IDs 201–300, gate 301–325, exploratory development 326–350 and protected 451–500. Raw inputs are 52 process measurements; identifiers are not model features. The primary TEP calibration study used a distinct allocation and endpoint. Published descriptions of Rieth data distinguish training and testing RNG seeds and distinct simulationRun values. They do not, on the evidence retrieved, establish independence of all fault-number/run-number combinations within the same numeric ID. See the dataset DOI and Reinartz et al. (2021), https://www.sciencedirect.com/science/article/pii/S0098135421000594. Treat numeric IDs as clusters; do not present 1,050 protected episodes as independent. Study B's formal binomial certificate remains conditional on the required calibration sampling assumptions (including within-class/cross-fault dependence and fixed class composition). Verify the original seed-generation code or run-level prefix fingerprints and, if necessary, develop a separately frozen cluster-level procedure. Do not reinterpret the existing certificate as unconditional or tune on protected data. **Resolved 17 Dec 2026 (D-050, D-051):** a pre-fault prefix fingerprint (`experiments/tep_seed_audit.py`) shows that the 21 runs sharing a simulationRun share one seed in both files, while training and testing seeds differ. Study B was re-analysed with seeds as the unit under a pre-registered Amendment 11 (`results/tep/seed_ltt.json`): certified at α = 0.10 (30 % eligible) and 0.05 (15 %), not at 0.02. Study C's numeric-group bootstrap already resamples seeds.

## Bibliography metadata audit

Checked existing entries against retrieved publication or dataset records. The archival 58-page report is retained byte-exact. Apply verified corrections in the separate submission copy.

| Ref | Check | Source |
|---|---|---|
| 1 | Title, authors, pages match; add missing DOI | https://doi.org/10.1016/j.automatica.2013.02.045 |
| 2 | DOI/title match | https://doi.org/10.1016/j.automatica.2008.08.013 |
| 3 | DOI/title and 2020 issue match (online 2018) | https://doi.org/10.1080/00207179.2018.1484171 |
| 4 | DOI/title match | https://doi.org/10.1016/j.ifacol.2017.08.504 |
| 5 | DOI/title match | https://doi.org/10.1016/j.conengprac.2018.08.013 |
| 6 | Correct pages to 14299–14308 | https://mlanthology.org/cvpr/2021/yan2021cvpr-positivecongruent/ |
| 7 | Title and author list match preprint | https://arxiv.org/abs/2107.01057 |
| 8 | DOI, pages 1010–1022 and authors match ACL; official title has typographical error | https://aclanthology.org/2023.findings-eacl.74/ |
| 9 | Page range 7076–7087 matches | https://proceedings.mlr.press/v119/mozannar20b.html |
| 10 | Title and author list match NeurIPS | https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html |
| 11 | DOI, authors, year and volume/issue match Stanford record; final page range to recheck | https://gsbpreserve.stanford.edu/view/32366/learn-then-test-calibrating-predictive-algorithms-to-achieve-risk-control |
| 12 | Title, authors and ICLR year match | https://openreview.net/forum?id=33XGfHLtZg |
| 13 | DOI and title match | https://doi.org/10.1214/23-AOS2276 |
| 14 | Publisher title/year/pages match | https://www.nature.com/articles/s42256-024-00964-x |
| 15 | Title, authors and identifier match | https://arxiv.org/abs/2408.13269 |
| 16 | Publisher DOI and title match | https://doi.org/10.1016/0098-1354(93)80018-I |
| 17 | Identifier and metadata corroborated by dataset descriptions; Dataverse page unavailable during this check | https://doi.org/10.7910/DVN/6C3JR1 |
| 18 | UCI confirms 2,205 cycles, DOI and CC BY 4.0; use source citation export for final date | https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems |
| 19 | DOI/title/year match | https://dblp.org/rec/conf/aaai/JanischPL19.html |
| 20 | PMLR title, authors, pages match | https://proceedings.mlr.press/v97/ma19c.html |

This is a metadata review, not a comprehensive full-text citation-to-claim audit. Original data licence terms must be verified for each release (particularly LiU-ICE). UCI CC BY 4.0 requires attribution. Avoid redistributing raw datasets by default.

## Release gates

- Private off-instance backup: still requires authenticated AMD access; see backup script/instructions.
- Coauthor sign-off: genuine review needed; no approval is implied by automated checks.
- Journal: Control Engineering Practice is the working target, not a submission commitment. Direct guide for authors was inaccessible during the check; verify live requirements before submission. Use a focused main manuscript with supplementary detail, editable source, highlights (Elsevier's general 85-character convention), data/code statement, funding/AI disclosures and author-approved CRediT statements. Do not invent funding, affiliation, ethics or conflict declarations.

## Executed hydraulic source audit

[Run 49458410797](https://github.com/bnssaanirudh/MICoRe/actions/runs/49458410797) passed using the exact source archive SHA-256. [Machine-readable audit](../evidence/physical_source_audit_20261215.json): 1,425 fitting and 780 test cycles, 146/48 nonoverlapping contiguous blocks, zero byte-identical resampled cycles across the split, 116/46 distinct four-component conditions, 18 shared combinations. 489/780 test cycles (62.69%) have a condition combination represented in fitting data. The other-component label-only majority probe attains 55.51% valve accuracy (test majority-class baseline 65.38%). This does not explain the near-perfect valve model score, and does not prove absence of confounding. A combination-held-out, temporally separated or independent rig evaluation is needed before asserting condition-independent performance. No raw files, model fitting or protected tuning were performed in this audit.
