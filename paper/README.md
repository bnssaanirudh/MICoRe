# Frozen-result paper assets

Build the initial results tables and figures without downloading TEP, installing R, or refitting a model:

```bash
python -m pip install -e ".[paper]"
python tools/build_paper_assets.py
# CSV and Markdown only, using the normal package dependencies:
python tools/build_paper_assets.py --no-figures
```

`assets/` contains six CSV tables (29 rows), readable Markdown, four SVG figures and a source manifest. Each CSV row identifies its result file and JSON path. `sources.json` records input SHA-256 values, original experimental provenance, exporter code hash and output hashes. The SVG export removes timestamps and fixes element identifiers for repeatability within a rendering environment.

The generator reads only the frozen held-out Chambers comparison, empirical Chambers harm, learning curves, LiU-ICE shifts and separate corrected TEP seed-level output. It rejects dirty source provenance and inconsistent counts/intervals. It does not compute new confidence intervals, retune thresholds, or interpret the TEP placebo's rounding artefact as evidence. Synthetic results and the superseded seen-pair primary interpretation are excluded.

The core result assets and [captions](captions.md) cover the primary comparison, harm, learning curve and shifts. Manuscript layout and author approval remain publication tasks. The empirical intervals and TEP targets must be interpreted with the limitations in [the framing note](../docs/paper_framing.md). Amendment 11 is authoritative; the old run-level analysis is superseded. Equal TEP gate results are not independent replications.
