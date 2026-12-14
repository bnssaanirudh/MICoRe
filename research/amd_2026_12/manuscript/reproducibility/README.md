# MICoRe-FUSE scientific visual atlas (36 figures)

This supplementary visual collection extends the integrated manuscript with evidence-based plots from the original historical work, frozen Study A, separate Study B, and AMD Study C V1–V6. `FIGURE_INDEX.csv` records the sources, interpretation, and proposed paper/supplement placement for every figure.

- `figures/`: annotated atlas pages, PNG and vector PDF.
- `paper_figures/`: cropped figure-only vector PDFs and 300 dpi PNG files, suitable for insertion into the manuscript. Captions and source references are in the figure index.
- `data/`: compact campaign archives, protected job/group tables, frozen protocol, primary-source extracts and new descriptive bootstrap table. The original Study A/B extract lists exact repository commit and Git blob identifiers.
- `build_visual_atlas.py`: CPU-only reproducible generation of annotated atlas pages and descriptive contrasts. Requires Python 3, NumPy, pandas, Matplotlib. Run `python build_visual_atlas.py` from any location; output is written alongside this directory and under `figures/`. The figure-only versions are crops of the vector figure pages.

Integrity: loaded 5,755 metrics reports across six campaign archives, independently matched the 360 protected job records to archive accuracy/trajectory/cost and 18,000 group records to per-job means; all protected groups are 451–500. Available original sidecar checksums for V3.1, V4, V5 and V6 confirmation matched. The primary V8 data extract comes from the frozen result files and historical proposal; it is a subset, not the full original repository.

Interpretation: do not pool distinct studies or count computational jobs as independent trials. Earlier historical results have incomplete provenance. The full V2 archive is truncated; only its compact metrics are used. The protected numeric-group resampling is descriptive; cross-fault simulator seed independence and physical leakage checks remain unresolved. Figure 34 is a post-hoc display of stored operating curves (no selection on protected outcomes); figure 36 is hypothetical condition reweighting, not a deployment estimate. Seed ranges are not confidence intervals. The physical graph and formal AMD joint certificate claims remain unestablished. Full model weights/raw traces are not part of the compact evidence.

No new models were trained and no frozen protocol was modified. The manuscript itself has not been overwritten; use the indexed figure shortlist for integration.
