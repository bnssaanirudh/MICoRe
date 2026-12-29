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
