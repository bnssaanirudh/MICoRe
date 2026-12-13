import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_preflight_reports_missing_data_and_insufficient_candidate_groups(tmp_path):
    root = Path(__file__).resolve().parents[1]
    manifests = tmp_path / 'data/manifests'
    manifests.mkdir(parents=True)
    shutil.copyfile(root / 'data/manifests/tep_rieth2017.json', manifests / 'tep_rieth2017.json')
    result = subprocess.run([sys.executable, str(root / 'tools/check_extension_readiness.py'),
                             '--root', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    report = json.loads(result.stdout)
    assert report['training_authorised'] is False and report['local_file_checks_pass'] is False
    assert all(not v['raw_manifest_match'] for v in report['checks'].values())
    assert [r['minimum_zero_harm_groups'] for r in report['calibration_planning']['examples']] == [59, 104]
    assert all(not r['zero_harm_target_feasible'] for r in report['calibration_planning']['examples'])
