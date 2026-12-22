from micore_fuse.acquisition.tep_readiness import candidate_register, validate_register

import pytest


def test_withdrawn_register_cannot_be_used_for_training():
    groups = candidate_register()
    assert set(groups) == {"train", "development", "calibration", "test"}
    assert all(not v["runs"] for v in groups.values())
    with pytest.raises(ValueError, match="no verified"):
        validate_register(groups)


@pytest.mark.parametrize("seed", [1, 200, 201, 325, 350, 351, 450, 451, 500])
def test_prior_and_reserved_numeric_groups_cannot_enter_new_confirmation(seed):
    groups = {r: {"source":"testing","runs":[seed]}
              for r in ("train","development","calibration","test")}
    with pytest.raises(ValueError, match="previously used or reserved"):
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
