import numpy as np
import pytest
from micore_fuse.acquisition.sequential import (
    FixtureEpisode, ObservedModels, validate_partitions, simulate, calibrate, fixture_partitions,
)

def test_group_overlap_is_rejected():
    groups = fixture_partitions()
    groups["test"] = groups["train"]
    with pytest.raises(ValueError, match="overlap"):
        validate_partitions(groups)

def test_policies_spend_matched_budget_and_no_acquisition_spends_zero():
    groups = fixture_partitions()
    model = ObservedModels.fit(groups["train"], excluded=groups["development"]+groups["calibration"]+groups["test"])
    ep = groups["development"][0]
    outcomes = [simulate(ep, model, policy=p, budget=4) for p in ("fixed","random","entropy","utility")]
    assert all(r["cost"] == 4 for r in outcomes)
    assert simulate(ep, model, policy="none", budget=4)["cost"] == 0
    assert all(len(r["trace"]) == len(ep.episode.times) for r in outcomes)
    assert all("truth" not in row for r in outcomes for row in r["trace"])

def test_fit_rejects_excluded_seed():
    groups = fixture_partitions()
    with pytest.raises(ValueError, match="overlap"):
        ObservedModels.fit(groups["train"], excluded=groups["train"][:1])

def test_group_calibration_counts_one_per_seed_and_fails_closed():
    # Two episodes share seed; any harm is one binary event.
    records = {"a": [{"seed":0,"harm":False,"utility":.1},{"seed":0,"harm":True,"utility":.1},
                     {"seed":1,"harm":False,"utility":.1}]}
    result = calibrate(records, alpha=.05, delta=.05)
    assert result["candidates"]["a"]["groups"] == 2
    assert result["candidates"]["a"]["harm_groups"] == 1
    assert result["selected"] is None and result["fallback"] == "retain"

def test_fixture_is_deterministic():
    a,b=fixture_partitions(),fixture_partitions()
    assert a["train"][0].episode == b["train"][0].episode
