"""Rebuild and compare Paper 1 derived evidence in a temporary directory.

Run from repository root: python -m experiments.verify_paper1_release
No source data access, model fitting, or modification of committed results.
"""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import pandas as pd


def verify_bytes(path, receipt):
    assert path.stat().st_size == receipt['bytes'], path
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == receipt['sha256'], path


def compare(actual, expected):
    if actual.suffix == '.csv':
        pd.testing.assert_frame_equal(pd.read_csv(actual), pd.read_csv(expected),
                                      check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
    elif actual.suffix == '.json':
        assert json.loads(actual.read_text()) == json.loads(expected.read_text()), actual
    else:
        assert actual.read_bytes() == expected.read_bytes(), actual


def main():
    from experiments.consolidate_paper1_notebooks import main as consolidate
    from experiments.verify_paper1_notebook_a import verify as verify_a

    root = Path(__file__).resolve().parents[1]
    results = root / 'results/paper1'
    full = results / 'full_evidence'
    notebook_dir = root / 'notebooks/paper1'
    archives = json.loads((full / 'manifest.json').read_text())
    notebooks = json.loads((notebook_dir / 'source_manifest.json').read_text())
    assert set(archives) == {'A', 'B', 'C', 'D'}
    assert set(notebooks) == {p.name for p in notebook_dir.glob('*.ipynb')}
    for name, receipt in notebooks.items():
        verify_bytes(notebook_dir / name, receipt)

    with tempfile.TemporaryDirectory() as tmp:
        input_dir = Path(tmp) / 'archives'
        input_dir.mkdir()
        output = Path(tmp) / 'rebuilt'
        for letter, receipt in archives.items():
            path = full / receipt['archive']
            verify_bytes(path, receipt)
            with zipfile.ZipFile(path) as z:
                assert len([n for n in z.namelist() if not n.endswith('/')]) == receipt['files'], path
                for figure in receipt['figures']:
                    candidates = [n for n in z.namelist() if Path(n).name == Path(figure).name]
                    assert len(candidates) == 1, figure
                    assert z.read(candidates[0]) == (full / figure).read_bytes(), figure
            shutil.copyfile(path, input_dir / path.name)
            if letter == 'A':
                checked = verify_a(path)
                assert checked == json.loads((results / 'tep_grouped_notebook_a/audit_receipt.json').read_text())
                print(json.dumps(checked, indent=2))
                # A has a separate compact export: compare every original aggregate member.
                with zipfile.ZipFile(path) as z:
                    for committed in sorted((results / 'tep_grouped_notebook_a').glob('*')):
                        if committed.name == 'audit_receipt.json':
                            continue
                        assert committed.name in z.namelist(), committed
                        assert committed.read_bytes() == z.read(committed.name), committed

        consolidate(input_dir, output)
        rebuilt_files = sorted(p for p in output.rglob('*') if p.is_file())
        for actual in rebuilt_files:
            compare(actual, results / actual.relative_to(output))
        rebuilt_audit = json.loads((output / 'consolidated_audit.json').read_text())
        for letter, receipt in archives.items():
            assert rebuilt_audit[letter]['metric_records'] == receipt['metric_records']
        assert rebuilt_audit['total_metric_records'] == sum(r['metric_records'] for r in archives.values())
        print(f'PASS: {len(rebuilt_files)} rebuilt summaries compared; four notebook sources and archives verified.')
        print('Artifact integrity only; not an independent raw-data or model reproduction.')


if __name__ == '__main__':
    main()
