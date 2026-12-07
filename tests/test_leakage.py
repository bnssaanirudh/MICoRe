import json
from pathlib import Path

import pandas as pd
import pytest

from micore_fuse.leakage import LIUICE_INPUTS, check_inputs, drop_pairs, label_window, standardiser, train_only
from micore_fuse.splits import ORDER

SPLITS = json.loads((Path(__file__).resolve().parents[1] / "results/protocol/splits.json").read_text())


def test_chambers_split_disjoint_and_test_is_strongest():
    dev, test = SPLITS["chambers"]["development"], SPLITS["chambers"]["test"]
    assert not set(dev) & set(test)
    target = lambda n: n.rsplit("_", 1)[0]
    assert len({target(n) for n in test}) == len(test) == 20
    for t in test:
        assert all(ORDER[d.rsplit("_", 1)[1]] < ORDER[t.rsplit("_", 1)[1]] for d in dev if target(d) == target(t))


def test_liuice_folds_partition_and_every_class_trains():
    rec = SPLITS["liuice"]["recordings"]
    classes = {v["class"] for v in rec.values()}
    for f in range(5):
        test = {r for r, v in rec.items() if v["fold"] == f}
        train = set(rec) - test
        assert test and not train & test
        assert {rec[r]["class"] for r in train} == classes
    assert rec["wltp_f_iml_4mm"]["fold"] != rec["wltp_f_iml_6mm"]["fold"]


def test_forbidden_inputs_rejected():
    assert check_inputs(["ir_1", "angle_2"]) == ["ir_1", "angle_2"]
    for bad in ("timestamp", "counter", "config", "intervention", "red", "pol_1", "v_board", "target"):
        with pytest.raises(ValueError, match="forbidden"):
            check_inputs(["ir_1", bad])
    assert check_inputs(["engine_speed"], LIUICE_INPUTS) == ["engine_speed"]
    for bad in ("time", "ir_1"):
        with pytest.raises(ValueError, match="forbidden"):
            check_inputs([bad], LIUICE_INPUTS)


def test_fit_refuses_test_recordings_and_scaler_ignores_nothing_else():
    cols = ["ir_1", "ir_2", "ir_3", "vis_1", "vis_2", "vis_3", "angle_1", "angle_2", "current"]
    df = pd.DataFrame({c: [1.0, 3.0] for c in cols})
    df["recording"] = ["a", "b"]
    with pytest.raises(ValueError, match="test recordings"):
        standardiser(df, {"b"})
    mean, std = standardiser(df, {"z"})
    assert mean.tolist() == [2.0] * 9 and std.tolist() == [1.0] * 9


def test_drop_pairs_removes_both_directions_only():
    ev = pd.DataFrame({"i": ["a", "b", "a", "c"], "j": ["b", "a", "c", "a"]})
    out = drop_pairs(ev, [("a", "b")])
    assert out.to_dict("list") == {"i": ["a", "c"], "j": ["c", "a"]}


def test_window_labels_follow_protocol():
    assert label_window(110, 115, 120) == "pre"
    assert label_window(115, 120, 120) == "pre"
    assert label_window(116, 121, 120) is None
    assert label_window(134, 139, 120) is None
    assert label_window(135, 140, 120) == "fault"
    assert label_window(138, 143, 127.9) is None  # FTP-75 onset from the file
    assert label_window(143, 148, 127.9) == "fault"
