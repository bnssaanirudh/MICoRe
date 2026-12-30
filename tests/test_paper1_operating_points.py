import pandas as pd
import pytest

from experiments.paper1_operating_points import calibration_pairs, coverage, summarize


def test_recording_segments_are_not_independent():
    x = pd.DataFrame([dict(method="g", beta=2, seed=1, fault=0, n=10, c=0, h=1, a=1),
                      dict(method="g", beta=2, seed=1, fault=1, n=90, c=10, h=0, a=10),
                      dict(method="g", beta=2, seed=2, fault=0, n=5, c=0, h=0, a=0)])
    r = summarize(x, ["method", "beta"], "recording", 2).iloc[0]
    assert r.utility == pytest.approx(.04)
    assert r.harm == .5
    assert r.override_rate == pytest.approx(.055)
    with pytest.raises(ValueError):
        summarize(pd.concat([x, x]), ["method", "beta"], "recording", 2)
    with pytest.raises(ValueError):
        summarize(x, ["method", "beta"], "recording", 3)


def test_seed_averages_class_runs_not_windows():
    x = pd.DataFrame([dict(gate="g", beta=2, seed=1, fault=i, n=10 if i else 100,
                           c=0, h=1 if i == 0 else 0, a=1 if i == 0 else 0) for i in range(18)])
    r = summarize(x, ["gate", "beta"], "seed", 1).iloc[0]
    assert r.harm == pytest.approx(1/18)
    assert r.utility == pytest.approx(-.02/18)
    with pytest.raises(ValueError):
        summarize(x.iloc[:-1], ["gate", "beta"], "seed", 1)


def test_actual_coverage_and_mismatch():
    x = pd.DataFrame([dict(method="g", a=2, n=10)])
    t = pd.DataFrame([dict(method="g", eligible=3, disagreements=5, accepted=2)])
    r = coverage(x, t, ["method"]).iloc[0]
    assert r.actual_window_override == .2
    assert r.actual_disagreement_override == .4
    with pytest.raises(ValueError):
        coverage(x, t.assign(accepted=3), ["method"])


def test_calibration_pairs_retain_negative_results():
    x = pd.DataFrame([dict(shard="s", head="S", calibration="raw", ece=.3, brier=.5, log_loss=.7),
                      dict(shard="s", head="S", calibration="temperature", ece=.2, brier=.5, log_loss=.8)])
    r = calibration_pairs(x).iloc[0]
    assert r.ece_delta < 0 < r.log_loss_delta
    assert r.brier_delta == 0
    with pytest.raises(ValueError):
        calibration_pairs(x.iloc[:1])

