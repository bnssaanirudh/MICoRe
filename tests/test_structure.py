import faultdiagnosistoolbox as fdt
import numpy as np
import pytest

from micore_fuse.structure import isolable_pairs, restrict_sensors


@pytest.fixture
def model():
    # e1: x1 = f1 term; e2: x2 = x1 + f2 term; e3: y1 = x1; e4: y2 = x2 (static chain)
    return fdt.DiagnosisModel(
        {
            "type": "MatrixStruc",
            "X": [[1, 0], [1, 1], [1, 0], [0, 1]],
            "F": [[1, 0], [0, 1], [0, 0], [0, 0]],
            "Z": [[0, 0], [0, 0], [1, 0], [0, 1]],
            "x": ["x1", "x2"],
            "f": ["f1", "f2"],
            "z": ["y1", "y2"],
        }
    )


def test_restrict_drops_measurement_equation(model):
    sub = restrict_sensors(model, {"y1"})
    assert sub.z == ["y1"] and sub.ne() == 3
    assert np.array_equal(sub.F, np.array([[1, 0], [0, 1], [0, 0]]))


def test_extra_sensor_gains_isolability(model):
    assert isolable_pairs(model, {"y1", "y2"}) == [("f1", "f2")]
    assert isolable_pairs(model, {"y2"}) == []


def test_unknown_sensor_rejected(model):
    with pytest.raises(ValueError, match="not sensors"):
        restrict_sensors(model, {"y9"})
