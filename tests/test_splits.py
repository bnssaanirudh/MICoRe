from micore_fuse.splits import chambers_split, liuice_class, liuice_folds, pair_folds, stream


def test_chambers_strongest_is_test_and_single_strength_dropped():
    names = ["red_mid", "red_strong", "osr_c_weak", "osr_c_mid", "osr_c_strong", "l_11_mid", "reference"]
    dev, test = chambers_split(names)
    assert test == ["osr_c_strong", "red_strong"]
    assert dev == ["osr_c_mid", "osr_c_weak", "red_mid"]


def test_liuice_class():
    assert [liuice_class(n) for n in ["wltp_NF_2", "ftp75city2_NF", "wltp_f_iml_4mm", "ftp75city2_f_pic_085"]] == [
        "nominal", "nominal", "f_iml", "f_pic"]


def test_liuice_folds_deterministic_and_every_class_in_every_training_set():
    recs = ["wltp_NF", "wltp_NF_2", "ftp75city2_NF", "wltp_f_iml_4mm", "wltp_f_iml_6mm"] + [
        f"{c}_f_{f}_{m}" for c in ("wltp", "ftp75city2") for f in ("pic", "pim", "waf") for m in ("085", "115")]
    a, b = liuice_folds(recs), liuice_folds(recs)
    assert a == b and set(a.values()) == {0, 1, 2, 3, 4}
    assert a["wltp_f_iml_4mm"] != a["wltp_f_iml_6mm"]


def test_stream_names_are_independent_and_repeatable():
    assert stream("a").random() == stream("a").random()
    assert stream("a").random() != stream("b").random()


def test_pair_folds_balanced_within_strata_and_repeatable():
    strata = {(f"a{i}", "b"): ("x" if i < 10 else "y") for i in range(20)}
    f = pair_folds(strata)
    assert f == pair_folds(strata)
    for s in "xy":
        counts = [sum(v == k for p, v in f.items() if strata[p] == s) for k in range(5)]
        assert max(counts) - min(counts) <= 1
