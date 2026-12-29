"""Failure checks for the archive-only Paper 1 preflight."""
import pytest

from experiments.paper1_fasttrack_preflight import check_runs, check_calibration

RUN = dict(c="2", h="1", a="4", n="10", beta="2", utility="0.0",
           harm="1", override_rate="0.4")


def test_run_metric_validation():
    assert check_runs([RUN]) == 1
    for change in ({"utility": "0.1"}, {"n": "0"}, {"a": "2"},
                   {"harm": "0"}, {"override_rate": "nan"}, {"beta": "1"}):
        with pytest.raises(ValueError):
            check_runs([{**RUN, **change}])


def test_calibration_pairing():
    raw = dict(shard="s", head="S", calibration="raw",
               ece="0.3", brier="0.5", log_loss="0.7")
    temp = dict(raw, calibration="temperature", ece="0.2",
                brier="0.5", log_loss="0.8")
    assert check_calibration([raw, temp]) == {
        "pairs": 1, "strict_improvements": {"ece": 1, "brier": 0, "log_loss": 0}
    }
    for rows in ([raw], [raw, raw, temp], [raw, dict(temp, ece="nan")]):
        with pytest.raises(ValueError):
            check_calibration(rows)
