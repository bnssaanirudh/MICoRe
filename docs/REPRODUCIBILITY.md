# Reproduction and evidence handling

The current standalone entry points are in `notebooks/v4/`: `MICoRe_FUSE_V4_A_Synthetic_PAPER.ipynb` and `MICoRe_FUSE_V4_B_Physical_External_PAPER.ipynb`.

Original instructions specify Colab, CPU runtime, no GPU/API keys, Drive mounting, bounded subprocesses, atomic receipts, checksums, and resume. Inspect settings, workload, package installs, downloads and output directories; preserve existing evidence and use a fresh output root. SMOKE is not PAPER evidence.

The uploaded common module matches the common source embedded in the notebook. The physical module is decoded from the notebook's source literal without executing it.

The original V4B ZIP includes `physical/chamber_pilot/{result.json,predictions.npz,split_audit.json}`, paired features/receipts, inventories, logs, `evidence_gate.json`, and the blocked PRONTO gate.

Notebook files were recovered through complete contiguous text reads, parsed as notebook JSON, and checked against recorded UTF-8 byte counts. A terminal LF omitted by the reader was restored where needed and recorded in `index/SOURCE_TEXT_RECOVERY.json`. This is documented text reconstruction, not an authenticated source-service digest comparison.

The files in `documents/text/` are complete PDF text extractions. Original PDFs, figures, layout and submission ZIPs remain pending; the extraction does not replace those originals.

Local verification before disconnection checked 1,282 source digests, 47 ZIP CRCs, 85 notebooks, 290 prediction hashes, 416 V4A primary AP rows and nine V4B AP rows. All training and archived bootstrap intervals were not rerun. These preparation/verification counts do not imply remote upload completeness.
