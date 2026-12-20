import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/evaluate_revision_trace.py'
spec = importlib.util.spec_from_file_location('revision_cli', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def inputs(tmp_path):
    trace, truth = tmp_path / 'trace.json', tmp_path / 'truth.json'
    trace.write_text(json.dumps([
        {'episode': 'run', 'step': 0, 'previous': None, 'candidate': 0, 'action': 'initial'},
        {'episode': 'run', 'step': 1, 'previous': 0, 'candidate': 1, 'action': 'revise'},
    ]))
    truth.write_text(json.dumps([{'episode': 'run', 'step': 0, 'label': 0},
                                 {'episode': 'run', 'step': 1, 'label': 1}]))
    return trace, truth


def test_file_scoring_preserves_inputs_and_uses_step_labels(tmp_path):
    trace, truth = inputs(tmp_path)
    before = (trace.read_bytes(), truth.read_bytes())
    result = module.score_files(trace, truth)
    assert result['counts']['beneficial_revisions'] == 1
    assert result['rates']['final_correct_fraction']['value'] == 1
    assert all(len(h) == 64 for h in result['inputs_sha256'].values())
    assert (trace.read_bytes(), truth.read_bytes()) == before
    assert result == module.score_files(trace, truth)


def test_duplicate_truth_is_not_silently_overwritten(tmp_path):
    trace, truth = inputs(tmp_path)
    rows = json.loads(truth.read_text())
    truth.write_text(json.dumps(rows + rows[:1]))
    with pytest.raises(ValueError, match='duplicate'):
        module.score_files(trace, truth)


def test_cli_writes_report_and_refuses_input_overwrite(tmp_path):
    trace, truth = inputs(tmp_path)
    output = tmp_path / 'summary.json'
    args = [sys.executable, str(SCRIPT), '--trace', str(trace), '--truth', str(truth)]
    completed = subprocess.run(args + ['--output', str(output)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(output.read_text())['risk_certificate'] is None
    before = trace.read_bytes()
    rejected = subprocess.run(args + ['--output', str(trace)], capture_output=True, text=True)
    assert rejected.returncode == 2 and trace.read_bytes() == before
