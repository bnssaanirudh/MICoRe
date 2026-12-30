"""Bounded historical physical-data reproduction; never changes frozen results.

Run with locked dependencies and PYTHONPATH=src from a clean checkout.
All fitting uses the existing historical runners and already selected settings.
This is not prospective validation, a TEP rerun, or a new GPU experiment.
"""
import argparse
import json
import math
import os
import platform
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def compare_frozen(expected, actual, path='result'):
    """Exact structure/counts/IDs; tolerate only floating-point roundoff."""
    assert type(expected) is type(actual), path
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), path
        for key, value in expected.items():
            compare_frozen(value, actual[key], f'{path}.{key}')
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare_frozen(a, b, f'{path}[{i}]')
    elif isinstance(expected, float):
        assert math.isfinite(expected) and math.isfinite(actual), path
        assert math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12), (path, expected, actual)
    else:
        assert expected == actual, (path, expected, actual)


def mask_nonselected(audit, selected):
    """Copy of an audit with the finite metric values of non-selected families blanked."""
    return dict(audit, families={
        f: v if f == selected else {k: None if isinstance(x, float) and math.isfinite(x) else x for k, x in v.items()}
        for f, v in audit['families'].items()})


def download_pinned(root, name):
    from micore_fuse.data.manifest import build_manifest, fetch, safe_extract
    from micore_fuse.provenance import verify_manifest

    manifest = json.loads((root / 'data/manifests' / f'{name}.json').read_text())
    raw = root / 'data/raw'
    out = raw / name
    if 'archive' in manifest:
        rec = manifest['archive']
        zip_path = raw / f'{name}.zip'
        got = fetch(rec['url'], zip_path, md5=rec['md5'], size=rec['bytes'])
        assert got['sha256'] == rec['sha256'], name
        safe_extract(zip_path, out)
    else:
        for rec in manifest['downloads']:
            got = fetch(rec['url'], out / rec['url'].rsplit('/', 1)[-1], md5=rec['md5'], size=rec['bytes'])
            assert got['sha256'] == rec['sha256'], name
    assert build_manifest(out) == manifest['files'], name
    return {'name': name, 'files': len(manifest['files']), 'manifest_sha256': verify_manifest(name, root)}


def reproduce(root, runner, output):
    dest = root / 'results' / output
    frozen_bytes = dest.read_bytes()
    expected = json.loads(frozen_bytes)
    env = dict(os.environ, PYTHONPATH=str(root / 'src'), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    start = time.monotonic()
    result = {'runner': runner, 'frozen_result': f'results/{output}', 'status': 'match'}
    try:
        subprocess.run([sys.executable, str(root / 'experiments' / runner)], cwd=root, env=env, check=True)
        actual = json.loads(dest.read_bytes())
        if runner == 'lock_splits.py':
            assert dest.read_bytes() == frozen_bytes, 'frozen split bytes changed'
        else:
            expected.pop('provenance')
            actual.pop('provenance')
            try:
                compare_frozen(expected, actual, output)
            except AssertionError as exc:
                if runner not in ('phase3_chambers_audit.py', 'phase3_liuice_audit.py'):
                    raise
                # D-084: only the metric values of the non-selected family are reported
                # instead of failing. Its settings and every other field stay strict.
                selected = expected['primary_family']
                compare_frozen(mask_nonselected(expected, selected), mask_nonselected(actual, selected), output)
                result.update(status='nonselected_mismatch', failure=str(exc), nonselected_families={
                    f: {'frozen': v, 'rerun': actual['families'][f]}
                    for f, v in expected['families'].items() if f != selected})
    except Exception as exc:
        result.update(status='mismatch_or_error', failure=f'{type(exc).__name__}: {exc}')
    finally:
        # Later checkpoints consume the committed input evidence, never a
        # regenerated file. The mismatch is preserved in the audit receipt.
        dest.write_bytes(frozen_bytes)
    result['seconds'] = round(time.monotonic()-start, 2)
    return result


def main(receipt):
    if not __debug__:
        raise RuntimeError('Do not run with optimized Python: checks must remain enabled.')
    source = Path(__file__).resolve().parents[1]
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--'], cwd=source, check=True)
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
    report = {'source_commit': sha, 'scope': 'selected historical physical Study A reruns; no new cohort', 'status': 'running', 'datasets': [], 'reruns': [], 'environment': {'platform': platform.platform(), 'python': sys.version, 'fit_threads': 2, 'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'scipy')}}}
    try:
        with tempfile.TemporaryDirectory(prefix='micore-paper1-repro-') as tmp:
            root = Path(tmp) / 'checkout'
            subprocess.run(['git', 'worktree', 'add', '--detach', str(root), sha], cwd=source, check=True)
            try:
                for name in ('chambers_lt_interventions_standard_v1', 'chambers_ground_truth'):
                    report['datasets'].append(download_pinned(root, name))
                for runner, output in [('structure_chambers.py', 'structure/chambers_signatures.json'),
                                       ('identity_probe.py', 'protocol/identity_probe.json'),
                                       ('phase3_chambers_audit.py', 'phase3/chambers_audit.json')]:
                    report['reruns'].append(reproduce(root, runner, output))
                report['datasets'].append(download_pinned(root, 'liuice_trainingdata_2027'))
                for runner, output in [('lock_splits.py', 'protocol/splits.json'),
                                       ('phase6_harm.py', 'phase6/harm_chambers.json'),
                                       ('phase3_liuice_audit.py', 'phase3/liuice_audit.json')]:
                    report['reruns'].append(reproduce(root, runner, output))
            finally:
                # Only the newly created disposable worktree is removed, never the source checkout.
                subprocess.run(['git', 'worktree', 'remove', '--force', str(root)], cwd=source, check=True)
        advisory = [r for r in report['reruns'] if r['status'] == 'nonselected_mismatch']
        for r in advisory:
            print(f"::warning title=Non-selected classifier family differs::{r['runner']}: {json.dumps(r['nonselected_families'])}")
        failed = [r['runner'] for r in report['reruns'] if r['status'] not in ('match', 'nonselected_mismatch')]
        if failed:
            raise AssertionError(f'Historical checkpoint mismatch/error: {failed}')
        report['status'] = 'pass_except_nonselected_family' if advisory else 'pass'
    except Exception as exc:
        report['status'] = 'failed'
        report['failure'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with receipt.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
            f.write('\n')
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    main(parser.parse_args().receipt.resolve())
