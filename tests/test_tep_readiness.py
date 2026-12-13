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


def _metadata_file(tmp_path, keys):
    import numpy as np

    path = tmp_path / "metadata.f32"
    # Permute column positions to exercise the converter's sidecar contract.
    np.asarray([[0] * len(keys), *zip(*(tuple(k) for k in keys), strict=True)],
               dtype="<f4").tofile(path)
    return path


def test_inventory_requires_exact_metadata_grid_and_no_signal_values(tmp_path):
    from micore_fuse.acquisition.tep_readiness import inventory_grid

    keys = [(f, r, s) for f in (1, 2) for r in (1, 2) for s in (1, 2)]
    columns = ["unused_signal", "faultNumber", "simulationRun", "sample"]
    got = inventory_grid(_metadata_file(tmp_path, keys[::-1]), columns,
                         faults=(1, 2), runs=2, samples=2, chunk_size=3)
    assert got == {"groups": 4, "rows": 8, "samples_per_group": 2}


@pytest.mark.parametrize("replacement", [(1, 1, 1), (1, 1, 3), (1, 1.5, 2), (3, 1, 2), (1, 1, float("nan"))])
def test_inventory_rejects_duplicate_missing_and_invalid_metadata(tmp_path, replacement):
    from micore_fuse.acquisition.tep_readiness import inventory_grid

    keys = [(f, r, s) for f in (1, 2) for r in (1, 2) for s in (1, 2)]
    keys[1] = replacement
    columns = ["unused_signal", "faultNumber", "simulationRun", "sample"]
    with pytest.raises(ValueError):
        inventory_grid(_metadata_file(tmp_path, keys), columns,
                       faults=(1, 2), runs=2, samples=2, chunk_size=1)
