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


def _rerun(tmp_path, monkeypatch, change):
    import json
    from experiments import paper1_raw_reproduction as audit

    dest = tmp_path / 'results/phase3/chambers_audit.json'
    dest.parent.mkdir(parents=True)
    original = json.dumps({'provenance': {}, 'primary_family': 'hgb', 'events': 10,
                           'families': {'logreg': {'f0': 'C=10', 'f1': 0.49}, 'hgb': {'f0': 'depth=5', 'f1': 0.76}}}).encode()
    dest.write_bytes(original)

    def fake_run(*args, **kwargs):
        changed = json.loads(original)
        change(changed)
        dest.write_text(json.dumps(changed))

    monkeypatch.setattr(audit.subprocess, 'run', fake_run)
    result = audit.reproduce(tmp_path, 'phase3_chambers_audit.py', 'phase3/chambers_audit.json')
    assert dest.read_bytes() == original
    return result


def test_nonselected_metric_is_reported_separately(tmp_path, monkeypatch):
    result = _rerun(tmp_path, monkeypatch, lambda d: d['families']['logreg'].update(f1=0.491))
    assert result['status'] == 'nonselected_mismatch'
    assert result['nonselected_families']['logreg']['rerun']['f1'] == 0.491


@pytest.mark.parametrize('change', [
    lambda d: d['families']['hgb'].update(f1=0.761),
    lambda d: d.update(events=11),
    lambda d: d.update(primary_family='logreg'),
    lambda d: d['families']['logreg'].update(f0='C=1'),
    lambda d: d['families']['logreg'].update(f1=float('nan')),
    lambda d: d['families'].pop('logreg'),
    lambda d: (d['families']['logreg'].update(f1=0.491), d.update(events=11)),
])
def test_every_other_difference_still_fails(tmp_path, monkeypatch, change):
    assert _rerun(tmp_path, monkeypatch, change)['status'] == 'mismatch_or_error'
