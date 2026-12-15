# Public GitHub checkout

The expanded report is preserved as [main.tex](main.tex) and [expanded_report.pdf](expanded_report.pdf), with all 43 vector PDF figures, nine expanded analytical tables, campaign source snapshots and compact results. The original report README and checksum manifest are byte-preserved.

## Compile the report

Use XeLaTeX twice from this directory (or latexmk with the XeLaTeX engine). The figure assets are present; no Python, GPU or private data is required to compile the paper.

## Reproduce the expanded analyses

First run `python prepare_public_report.py` (Python 3.12+ recommended). It reassembles V3.1 from the exact verified parts in the sibling evidence directory and checks the original report package checksums. Then run `python expand_analysis.py`, `python reproduce_protected_contrasts.py` and the atlas regeneration scripts as needed. Consult the preserved [README](README.md).

The full V1 CPU archive, containing raw prediction arrays and run logs, is intentionally private. Its four public JSON records remain in the sibling evidence directory. The helper explicitly reports this omission; it does not claim a complete private training replication. Full checkpoint and trace backup, physical leakage checks, independent confirmation assumptions, author review and journal selection remain open. The report is an author-review draft. No protected retuning or new experimental result is claimed.

## Automated clean-checkout validation (15 December 2026)

Install Python 3.12, NumPy 2.2.6 and pandas 2.2.3, then from the repository root run:

```bash
python -m pip install numpy==2.2.6 pandas==2.2.3
python research/amd_2026_12/scripts/validate_public_bundle.py
```

The validator checks committed asset checksums and PDF signatures, reconstructs the split V3.1 archive, regenerates the core and expanded tables in a temporary copy, and compares the results with committed tables using numerical tolerances. It does not modify the checkout. With latexmk and XeLaTeX installed, append `--latex` to compile and inspect the report log. On Ubuntu 24.04 the TeX build requires the `lmodern`, `fonts-lmodern`, `fonts-liberation`, `fonts-liberation2`, `texlive-lang-english`, `texlive-xetex`, `texlive-latex-extra`, `texlive-fonts-recommended` and `latexmk` packages.

The [first GitHub Actions run](https://github.com/bnssaanirudh/MICoRe/actions/runs/49457443665) passed the public-evidence job: 137 report checksums after reconstruction, 1,873 completed V6 jobs, 360 protected evaluations, 18,000 group records, 3,038 unchanged exploratory files, 108 contrasts, and nine expanded CSVs. Its manuscript job stopped because the runner lacked lmodern.sty; the CI dependency list was corrected subsequently. See the latest Actions run for the current build status.

These are automated public-bundle checks, not an independent author's review or a full training replication. No protected evidence, original protocol, or archived manuscript source has been modified.
