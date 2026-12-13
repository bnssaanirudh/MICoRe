from micore_fuse.acquisition.tep_readiness import candidate_register, validate_register

import pytest


def test_candidate_groups_exclude_all_previously_used_run_numbers():
    groups = candidate_register()
    assert set(groups) == {"train", "development", "calibration", "test"}
    assert sum(len(v["runs"]) for v in groups.values()) == 300
    assert all(min(v["runs"]) > 200 for v in groups.values())
    validate_register(groups)


def test_reused_and_overlapping_run_numbers_fail_closed():
    groups = candidate_register()
    groups["train"]["runs"][0] = 50
    with pytest.raises(ValueError):
        validate_register(groups)
    groups = candidate_register()
    groups["test"]["runs"][0] = groups["train"]["runs"][0]
    with pytest.raises(ValueError):
        validate_register(groups)


def test_wrong_source_and_empty_group_rejected():
    groups = candidate_register()
    groups["calibration"]["source"] = "training"
    with pytest.raises(ValueError):
        validate_register(groups)
    groups = candidate_register()
    groups["test"]["runs"] = []
    with pytest.raises(ValueError):
        validate_register(groups)
