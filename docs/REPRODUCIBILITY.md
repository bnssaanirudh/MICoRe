# Reproduction and evidence handling

Download and extract the full repository release archive before restoring saved arrays. It includes all recovered original ZIPs, documents, figures, source notebooks, code and experiment records. Run `python tools/restore_collection.py`; this recreates saved-array/table paths from their exact ZIP members and verifies SHA-256. It refuses to overwrite a different existing file. Repeating it accepts matching existing files.

Run `python tools/verify_saved_results.py` with NumPy and scikit-learn to check saved metrics and source integrity. This recomputes 416 primary V4A method/world AP scores and nine physical AP scores; checks 290 prediction hashes, original ZIP CRCs and the source digest manifest. It does not rerun training or bootstrap intervals.

The latest standalone entry points are the V4A synthetic and V4B physical/external notebooks, also copied into their `experiments/v4a/` and `experiments/v4b/` working layouts. Their original instructions specify Colab CPU, no GPU/API keys, Drive mounting, bounded subprocesses, atomic receipts, checksums and resume. Inspect settings, package installations, downloads, workload and output roots. Use a fresh output directory and preserve the archived evidence. SMOKE is not PAPER evidence.

Historical notebooks include one-seed/quick/smoke, oracle, transductive and skipped-sweep settings. An executed filename or a success marker is not proof of a full confirmatory study. Follow original manifests, truth-access restrictions and split protocol.

V4A per-unit results/predictions are in `experiments/v4a/units/`; inspect `analysis.json`, `status.json`, `summary.csv` and `evidence_gate.json`. V4B includes `physical/chamber_pilot/`, paired-feature receipts, source inventories and blocked PRONTO/external gates. Row-disjoint temporal testing does not establish independent-run physical generalization.

The source inventory distinguishes recovered bytes, filename/size alias matches, and 17 missing originals. Manuscript text extractions preserve retrieved text, not original PDF layout, figures or binary bytes. Historical research claims retain their original scientific status.
