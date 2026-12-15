#!/usr/bin/env python3
"""Validate the public research bundle without editing the checkout.

This checks archived evidence and paper reproducibility, not fresh GPU training,
physical leakage, simulator independence or clinical/industrial safety.
Requires Python 3.12+; the optional --latex check requires latexmk/XeLaTeX.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# The manuscript package intentionally omits the original private V1 CPU archive.
PRIVATE = "data/micore_fast_cpu_evidence.tar.gz"
V3 = "data/micore_v3_1_metrics.tar.gz"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def run(script, cwd):
    print(f"Running {script.relative_to(cwd)}", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=cwd, check=True)

def compare_csv(original, regenerated):
    with original.open(newline="", encoding="utf-8") as a, regenerated.open(newline="", encoding="utf-8") as b:
        for i, (left, right) in enumerate(itertools.zip_longest(csv.reader(a), csv.reader(b)), 1):
            require(left is not None and right is not None and len(left) == len(right),
                    f"{original.name}: differing shape at row {i}")
            for j, (x, y) in enumerate(zip(left, right), 1):
                if x == y:
                    continue
                try:
                    n, m = float(x), float(y)
                except ValueError:
                    raise ValueError(f"{original.name}: differing text at row {i}, column {j}") from None
                require((math.isnan(n) and math.isnan(m)) or math.isclose(n, m, rel_tol=1e-10, abs_tol=1e-12),
                        f"{original.name}: differing numeric value at row {i}, column {j}: {x} != {y}")

def check_manifest_paths(report, *, prepared):
    entries = []
    for line in (report / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        rel = rel.lstrip("*").strip()
        require(re.fullmatch(r"[0-9a-f]{64}", expected) is not None, f"Invalid digest: {rel}")
        path = report / rel
        require(path.resolve().is_relative_to(report.resolve()), f"Unsafe path: {rel}")
        if not path.exists() and rel in ({PRIVATE} if prepared else {PRIVATE, V3}):
            continue
        require(path.is_file(), f"Missing report asset: {rel}")
        require(digest(path) == expected, f"Report checksum mismatch: {rel}")
        entries.append(rel)
    require(len(entries) == len(set(entries)), "Duplicate report manifest entries")
    print(f"PASS: {len(entries)} report asset checksums")
    return entries

def check_figures(report):
    tex = (report / "main.tex").read_text(encoding="utf-8")
    refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    require(len(refs) == len(set(refs)) == 43, "Expected 43 unique figure references")
    require(tex.count(r"\begin{longtable}") == 31, "Expected 31 longtables")
    require(tex.count(r"\bibitem") == 20, "Expected 20 bibliography entries")
    for rel in refs + ["expanded_report.pdf"]:
        path = report / rel
        require(path.is_file(), f"Missing PDF: {rel}")
        with path.open("rb") as handle:
            require(handle.read(5) == b"%PDF-", f"Invalid PDF signature: {rel}")
    print("PASS: 43 figure references, 31 tables, 20 references, archived PDF signature")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex", action="store_true", help="Compile the report in the temporary copy")
    args = parser.parse_args()
    report = ROOT / "manuscript"
    check_manifest_paths(report, prepared=False)
    check_figures(report)
    with tempfile.TemporaryDirectory(prefix="micore-public-validation-") as tmp:
        clone = Path(tmp) / ROOT.name
        shutil.copytree(ROOT, clone)
        local_report = clone / "manuscript"
        run(local_report / "prepare_public_report.py", clone)
        check_manifest_paths(local_report, prepared=True)
        run(clone / "scripts" / "verify_and_summarize.py", clone)
        run(clone / "scripts" / "paper_analysis.py", clone)
        for name in ("protected_jobs.csv", "protected_groups.csv", "protected_summary.csv", "protected_contrasts.csv"):
            compare_csv(ROOT / "tables" / name, clone / "tables" / name)
        run(local_report / "expand_analysis.py", clone)
        run(local_report / "reproduce_protected_contrasts.py", clone)
        tables = sorted((report / "analysis_tables").glob("*.csv"))
        require(len(tables) == 9, "Expected nine expanded analytical CSVs")
        for original in tables:
            compare_csv(original, local_report / "analysis_tables" / original.name)
        compare_csv(report / "data" / "manuscript_selected_contrasts.csv",
                    local_report / "data" / "manuscript_selected_contrasts.csv")
        print("PASS: four core CSVs, nine expanded CSVs and selected manuscript contrasts reproduced")
        if args.latex:
            subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                           cwd=local_report, check=True)
            log = (local_report / "main.log").read_text(encoding="utf-8", errors="replace")
            require(not re.search(r"There were undefined references|Citation .+ undefined|Reference .+ undefined|Overfull \\[hv]box|Missing character:", log),
                    "LaTeX log contains unresolved references, overfull boxes or missing glyphs")
            require((local_report / "main.pdf").is_file(), "No compiled PDF")
            print("PASS: XeLaTeX build and log check")
    print("PASS: public bundle validation completed; source checkout untouched.")
    print("LIMITS: private raw data/weights/traces, external validation and author review are outside this check.")

if __name__ == "__main__":
    main()
