import json
from pathlib import Path

import pytest

from experiments.verify_paper1_release import compare, verify_bytes


def test_hash_rejects_tampering(tmp_path):
    p = tmp_path / 'x'
    p.write_bytes(b'abc')
    receipt = {'bytes': 3, 'sha256': 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'}
    verify_bytes(p, receipt)
    p.write_bytes(b'abd')
    with pytest.raises(AssertionError):
        verify_bytes(p, receipt)


def test_comparison_numeric_tolerance_and_failure(tmp_path):
    a, b = (tmp_path / name for name in ('a.csv', 'b.csv'))
    a.write_text('key,value\nx,0.1\n')
    b.write_text('key,value\nx,0.10000000000000002\n')
    compare(a, b)
    b.write_text('key,value\nx,0.11\n')
    with pytest.raises(AssertionError):
        compare(a, b)


def test_json_comparison_checks_content(tmp_path):
    a, b = (tmp_path / name for name in ('a.json', 'b.json'))
    a.write_text(json.dumps({'threshold': 3, 'n': 100}))
    b.write_text(json.dumps({'n': 100, 'threshold': 3}, indent=2))
    compare(a, b)
    b.write_text(json.dumps({'threshold': 4, 'n': 100}))
    with pytest.raises(AssertionError):
        compare(a, b)
