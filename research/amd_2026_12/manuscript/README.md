# MICoRe-FUSE — Complete integrated research report
Evidence cutoff: 14 December 2026. Author-review draft, not a journal submission.

## Build in Overleaf
1. Upload this ZIP as a new Overleaf project.
2. Set the main document to `main.tex` and compiler to XeLaTeX.
3. Recompile twice (or use latexmk) to resolve the contents, citations and appendix figure references.

## Build locally
With a full TeX Live installation:
```
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```
Or run `xelatex -interaction=nonstopmode -halt-on-error main.tex` twice.
The bundled vector PDF figures are used directly; no Python or GPU is needed to compile the report.

## Contents
- `main.tex`: full source; 12 main-text figures, 31 additional figures in Appendix C, 22 longtables (including the atlas index), 18 numbered bibliography entries.
- `figures/`: seven original manuscript vector figures.
- `atlas_figures/`: 36 vector analytical figures (five used in the main report).
- `FIGURE_INDEX.csv`: original atlas IDs, descriptions, sources, interpretation, and new report placement.
- `data/`: available compact metrics archives, protected job/group records, source extracts and frozen protocol.
- `reproduce_protected_contrasts.py`: regenerates the selected descriptive contrasts.
- `reproducibility/`: atlas build and figure-export scripts.
- `SHA256SUMS.txt`: checksums for the packaged assets.

## Optional CPU-side analysis
Install Python 3 with numpy, pandas, matplotlib and PyMuPDF. From the project directory:
```
python reproduce_protected_contrasts.py
python reproducibility/build_visual_atlas.py
python reproducibility/export_paper_figures.py
```
The latter scripts regenerate the atlas in the reproduction directory and an annotated atlas PDF at the project root. They do not overwrite the report's `atlas_figures/` inputs. Some generated analysis tables are written into `data/`; retain the supplied archive as a reference. The report uses the original, supplied vector figures, not newly trained model outputs.

## Scientific scope and outstanding work
The original frozen physics-informed study, TEP risk calibration and later AMD robustness extension are separate studies. Reported historical prototypes have incomplete provenance; the full V2 archive was truncated and only the compact metrics are included. Numeric-group bootstrap intervals are descriptive. Full model weights, raw traces, independent simulator-seed verification, physical leakage checks and final coauthor and journal-format approval remain outstanding. Bibliographic content is retained from the integrated author-review manuscript; this packaging step does not re-verify external references. The revised report compiles with XeLaTeX without undefined citations/references, overfull boxes, or missing-character warnings; the selected contrast reproduction matches the original supplied table exactly.

## Expanded revision — 14 December 2026
- `main.tex`: 58-page report, 43 figures, 31 tables, 20 references.
- Appendices E and F provide full protected configuration, early/trajectory/final, lower-tail group, acquisition, routing, alarm/forecast, gate-grid and seed sensitivity tables, plus replay and publication checks.
- `expand_analysis.py`: regenerates nine CSV files in `analysis_tables/` using NumPy/pandas. Run from the project root with Python. The script checks the confirmation manifest and all 360 job and 18,000 group records before regenerating them.
- `data/` now includes both original V6 compact archives.
- `reproducibility/campaign_source/`: 56 available original campaign source/test/support files; includes original and MIOpen-patched V6 implementation. The archived run scripts assume the staged server paths and dependencies, and require the private model checkpoint backups for full retraining/replay. No raw dataset or checkpoint bytes are included.
- The preserved original `reproducibility/verify_and_summarize.py` expects the original paper package layout; the new `expand_analysis.py` is directly runnable in this report bundle.
- Overleaf: main.tex, XeLaTeX. No GPU/Python needed to compile.
- This is an author-review report and not a claim that the open leakage, simulator independence or author/publication checks have been resolved.

## Public GitHub checkout

The expanded report is preserved here as `main.tex` and `expanded_report.pdf`, with 43 vector PDFs, nine expanded analytical tables, campaign source snapshots and compact results. Compile directly with XeLaTeX (twice); figures are already embedded as separate assets. For CPU analysis, first run `python prepare_public_report.py` to reconstruct the original V3.1 archive from the verified parts in the sibling evidence directory and check the original package asset manifest. Then run `python expand_analysis.py`, `python reproduce_protected_contrasts.py`, and the atlas regeneration scripts as needed. The full V1 CPU archive containing raw prediction arrays and run logs is intentionally private; its four public JSON records remain in the sibling evidence directory. The manifest is retained verbatim from the Overleaf handoff; the helper reports this private omission explicitly. No GPU or private data are needed to compile the LaTeX report. The final report remains an author-review draft, not an accepted manuscript.
