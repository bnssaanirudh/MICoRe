# Full archive and exact record restoration

The repository release asset `MICoRe_Research_Records.zip` contains every recovered original ZIP archive, original recovered documents/figures, all 85 distinct notebook sources, code, readable result records, source provenance and current research plans.

Saved `.npz` arrays are retained within the original ZIPs. `index/ARCHIVED_ARRAYS.json` maps their working/canonical paths to exact source members and SHA-256 digests. `python tools/restore_collection.py` recreates the paths after extraction; no external download, API key, model training or nonstandard package is required. Existing differing files are not overwritten.

Large archives and other binary assets are published as the repository release rather than repeated in the Git working tree. The code tree retains readable notebooks, modules, JSON/CSV summaries, audits and indexes. Some large tables are also supplied through the release.

`index/UNIQUE_FILES.csv` identifies 1,282 distinct recovered contents. `index/SOURCE_OCCURRENCES.csv` retains 3,481 original names/archive memberships. All 47 recovered original ZIP byte streams remain intact. The release checksum file permits verification of the downloaded bundle.

Seventeen identified source originals are still unavailable; see `index/MISSING_SOURCE_BYTES.csv`. The release does not fabricate these files. Relevant manuscript/proposal text extractions are retained separately.
