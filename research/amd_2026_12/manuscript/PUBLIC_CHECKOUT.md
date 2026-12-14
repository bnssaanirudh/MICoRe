# Public GitHub checkout

The expanded report is preserved as [main.tex](main.tex) and [expanded_report.pdf](expanded_report.pdf), with all 43 vector PDF figures, nine expanded analytical tables, campaign source snapshots and compact results. The original report README and checksum manifest are byte-preserved.

## Compile the report

Use XeLaTeX twice from this directory (or latexmk with the XeLaTeX engine). The figure assets are present; no Python, GPU or private data is required to compile the paper.

## Reproduce the expanded analyses

First run `python prepare_public_report.py` (Python 3.12+ recommended). It reassembles V3.1 from the exact verified parts in the sibling evidence directory and checks the original report package checksums. Then run `python expand_analysis.py`, `python reproduce_protected_contrasts.py` and the atlas regeneration scripts as needed. Consult the preserved [README](README.md).

The full V1 CPU archive, containing raw prediction arrays and run logs, is intentionally private. Its four public JSON records remain in the sibling evidence directory. The helper explicitly reports this omission; it does not claim a complete private training replication. Full checkpoint and trace backup, physical leakage checks, independent confirmation assumptions, author review and journal selection remain open. The report is an author-review draft. No protected retuning or new experimental result is claimed.
