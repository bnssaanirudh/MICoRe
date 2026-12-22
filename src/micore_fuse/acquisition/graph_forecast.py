"""Small causal graph-message and next-observation ablations for the fixture.

The graph is a fixture topology, not TEP physics. Fixed message aggregation plus
a trained MLP head is a minimal graph-informed neural baseline, not a full learned
industrial temporal GNN/world model. No hidden sensors enter features.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import masked_features
from .replay import Replay

def graph_features(obs, adjacency):
    x=masked_features(obs,window=6).reshape(len(obs.channels),-1)
    a=np.asarray(adjacency,float)
    if a.shape!=(len(x),len(x)) or (a<0).any() or not np.isfinite(a).all():
        raise ValueError("invalid adjacency")
    msg=(a/np.maximum(1,a.sum(axis=1,keepdims=True)))@x
    return np.concatenate((x.ravel(),msg.ravel()))

def _observations(episodes):
    for e in episodes:
        r=Replay(e.episode,("s0","s1"),{"p0":1,"p1":1,"p2":1},4)
        for k,y in enumerate(e.truth):
            o=r.snapshot()
            if o.available:r.acquire(o.available[k%len(o.available)])
            o=r.snapshot()
            nxt=e.episode.values[k+1][:2] if k+1<len(e.truth) else None
            yield o,y,nxt
            if k+1<len(e.truth):r.advance()

def run_ablations(train, development):
    if {e.seed for e in train}&{e.seed for e in development}:raise ValueError("seed overlap")
    tr=list(_observations(train));dv=list(_observations(development))
    fixture=np.eye(5)
    for a,b in ((0,2),(0,3),(1,4)):
        fixture[a,b]=fixture[b,a]=1
    perm=np.random.default_rng(42).permutation(5)
    graphs={"no_edges":np.eye(5),"fixture_edges":fixture,"random_edges":fixture[np.ix_(perm,perm)]}
    out={}
    for name,adj in graphs.items():
        x=np.stack([graph_features(o,adj) for o,_,_ in tr]);v=np.stack([graph_features(o,adj) for o,_,_ in dv])
        m=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),max_iter=60,
                 random_state=42,solver="adam",early_stopping=False)).fit(x,[y for _,y,_ in tr])
        out[name]={"accuracy":float(np.mean(m.predict(v)==[y for _,y,_ in dv])),
                   "development_samples":len(dv)}
    def forecast_rows(rows):
        return [(masked_features(o,window=6),nxt,o.history[-1].values[:2]) for o,_,nxt in rows if nxt is not None]
    t=forecast_rows(tr);v=forecast_rows(dv)
    reg=make_pipeline(StandardScaler(),Ridge(alpha=2)).fit([row[0] for row in t],[row[1] for row in t])
    truth=np.asarray([row[1] for row in v]);p=reg.predict([row[0] for row in v]);baseline=np.asarray([row[2] for row in v])
    return {"graph":out,"world_model":{"ridge_next_observation_mae":float(np.abs(p-truth).mean()),
              "persistence_mae":float(np.abs(baseline-truth).mean()),"evaluated_targets":int(truth.size)},
              "evidence":"synthetic_fixture_only"}
