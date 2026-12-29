import numpy as np
import pytest

from experiments.phase6_protocol_completion import calibration, native


def test_calibration_on_known_values():
    P, y = np.array([[0.8, 0.2], [0.8, 0.2]]), np.array([0, 1])
    c = calibration(P, y, np.ones(2))
    assert c["ece"] == pytest.approx(0.3)  # confidence 0.8, accuracy 0.5
    assert c["brier"] == pytest.approx((0.08 + 1.28) / 2)
    assert c["log_loss"] == pytest.approx(-(np.log(0.8) + np.log(0.2)) / 2)
    assert calibration(P, y, np.array([1.0, 0.0]))["ece"] == pytest.approx(0.2)  # weights count


def test_native_metrics_with_nominal_in_the_middle():
    # columns: fault a, nominal, fault b
    P = np.array([[0.1, 0.8, 0.1], [0.6, 0.3, 0.1], [0.6, 0.2, 0.2], [0.1, 0.3, 0.6], [0.1, 0.7, 0.2]])
    m = native(P, np.array([1, 1, 0, 0, 2]), 1)
    assert m["FAR"] == pytest.approx(1 / 2)
    assert m["TDR"] == pytest.approx(2 / 3)
    assert m["FIA"] == pytest.approx((0.75 + 1 / 7) / 2)
    assert m["score"] == pytest.approx((1 - m["FAR"] + m["TDR"] + m["FIA"]) / 3)
