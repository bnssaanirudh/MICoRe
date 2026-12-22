import numpy as np
from micore_fuse.acquisition.replay import Replay
from micore_fuse.acquisition.sequential import fixture_partitions
from micore_fuse.acquisition.graph_forecast import graph_features, run_ablations

def test_graph_features_never_use_hidden_values():
    e=fixture_partitions()["train"][0].episode
    a=Replay(e,("s0","s1"),{"p0":1,"p1":1,"p2":1},1)
    x=graph_features(a.snapshot(),np.eye(5))
    assert x.shape==(110,) and np.isfinite(x).all()
    a.acquire("p0")
    assert not np.array_equal(x,graph_features(a.snapshot(),np.eye(5)))

def test_ablation_reports_all_matched_variants():
    g=fixture_partitions()
    result=run_ablations(g["train"],g["development"])
    assert set(result["graph"])=={"no_edges","fixture_edges","random_edges"}
    assert result["world_model"]["evaluated_targets"]>0
    assert all(0<=r["accuracy"]<=1 for r in result["graph"].values())
