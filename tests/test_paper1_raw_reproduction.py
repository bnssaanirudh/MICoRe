import pytest

from experiments.paper1_raw_reproduction import compare_frozen


def test_counts_and_split_ids_must_match():
    with pytest.raises(AssertionError, match='count'):
        compare_frozen({'count': 11}, {'count': 10})
    with pytest.raises(AssertionError, match='ids'):
        compare_frozen({'ids': ['a', 'b']}, {'ids': ['b', 'a']})


def test_float_roundoff_but_not_changed_metrics():
    compare_frozen({'utility': 0.17}, {'utility': 0.17000000000000003})
    with pytest.raises(AssertionError, match='utility'):
        compare_frozen({'utility': 0.17}, {'utility': 0.171})


def test_rejects_unexpected_fields_and_boolean_counts():
    with pytest.raises(AssertionError):
        compare_frozen({'count': 1}, {'count': True})
    with pytest.raises(AssertionError):
        compare_frozen({'a': 1}, {'a': 1, 'b': 2})

def test_checkpoint_mismatch_restores_evidence_and_reports_selected_family(tmp_path, monkeypatch):
    import json
    from experiments import paper1_raw_reproduction as audit

    dest = tmp_path / 'results/phase3/chambers_audit.json'
    dest.parent.mkdir(parents=True)
    frozen = {'provenance': {}, 'primary_family': 'hgb',
              'families': {'logreg': {'f1': 0.49}, 'hgb': {'f1': 0.76}}, 'events': 10}
    original = json.dumps(frozen).encode()
    dest.write_bytes(original)

    def fake_run(*args, **kwargs):
        changed = json.loads(original)
        changed['families']['logreg']['f1'] = 0.491
        dest.write_text(json.dumps(changed))

    monkeypatch.setattr(audit.subprocess, 'run', fake_run)
    result = audit.reproduce(tmp_path, 'phase3_chambers_audit.py', 'phase3/chambers_audit.json')
    assert result['status'] == 'mismatch_or_error'
    assert result['selected_family_and_other_fields_match']
    assert dest.read_bytes() == original
