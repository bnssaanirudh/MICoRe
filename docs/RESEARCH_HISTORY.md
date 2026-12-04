# Research history

The recovered corpus contains several problem formulations. Their metrics cannot be treated as points on a single improvement curve.

| Stage | Recovered finding | Lesson |
|---|---|---|
| Original MICoRe learned graph | Executed quick run: MCC 0.3922, graph F1 0 | Stable graph recovery was not established |
| MICoRe-H | Support AUPRC 0.2173, MCC 0.5632 in a quick single-seed run | Representation and support gates failed |
| MICoRe-CH | Historical smoke output: support AUPRC about 0.2562, graph F1 about 0.6667 | Nearly uniform edge gates and worsened deintervention diagnostics required revision |
| CIR oracle-first | Support AUPRC about 0.9962, AUROC 0.9990 | Residual inference can work with true graph/coordinates; this does not prove latent recovery |
| Definitive v2 | Best integrated quick result AUPRC about 0.5315; oracle about 0.9925 | A large representation/oracle gap remained |
| MICoRe-RS | Integrated AUPRC about 0.1867, graph F1 0 | Residual-separable design was inadequate in the recovered quick setting |
| ARM | Executed final and five-seed validation notebooks recovered | Preserve source-specific settings and diagnostics rather than extrapolating from the notebook names |
| KBS/KG | Manuscript reported ten-seed support AUPRC 0.559 ± 0.210, MCC 0.811 ± 0.074, IRA 0.602 ± 0.213, ECE 0.259 ± 0.112 | Historical aggregate evidence; incomplete original raw predictions/checkpoints |
| FUSE Phase 2 NB01–NB09 | Executed protocol, simulator, alignment, mixture, graph ensemble, detection, source-loss, calibration, and wrong-graph studies | Preliminary fusion and calibration behavior became explicit |
| FUSE V3 N10–N21 | Frozen localization and robustness campaign; original smoke and later reviewed records | Labels, world-level pairing, ablations, and truth access require explicit auditing |
| FUSE V4 N22–N30 | Standalone PAPER-mode sources and first execution package | Source code and configuration are distinct from completed scientific campaigns |
| V4A/V4B, 27 November | 290-unit synthetic campaign and physical/external pilot archives recovered | Stronger synthetic results coexist with a negative physical comparison and incomplete external validation |
| 2 December proposal | Ten-page dossier and roadmap; V4 then described from conversation records | Later recovery of raw V4 archives improves evidence access but does not close scientific gates |
| 3 December repository consolidation | Deduplicated corpus, original archives, source map, refreshed documentation | This is a collection/verification task, not a fresh training campaign |

See the original audits and research records under `records/` for configuration details, skipped sweeps, adjacency-convention corrections, and the distinction between oracle, transductive, smoke, and confirmatory evidence.

The prior GitHub tree at commit `0a0b710fdeb9a5d8a0eb925ed74b347110fecf4e` contains an older learned-graph/dashboard implementation. During the authorized update it will be retained under `legacy/pre-fuse-2026-06-09/` and remain reachable in Git history.
