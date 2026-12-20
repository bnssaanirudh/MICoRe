"""Engineering-only causal learned acquisition integration; never reads TEP files.

Fixture data are generated separately from published-data evidence. A future real
runner needs an approved source and seed manifest before connecting its adapter.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from micore_fuse.leakage import train_only, check_inputs
from .replay import Episode, Replay, Observation, Frame
from .features import masked_features

@dataclass(frozen=True)
class FixtureEpisode:
    seed: int
    episode: Episode
    truth: tuple[int, ...]

def fixture_partitions():
    """Deterministic software fixture only, deliberately not a process simulator."""
    groups={}
    channels=("s0","s1","p0","p1","p2")
    for role, seeds in {"train":range(0,24),"development":range(24,32),
                        "calibration":range(32,48),"test":range(48,60)}.items():
        groups[role]=[]
        for seed in seeds:
            for label in (0,1,2):
                rng=np.random.default_rng(seed*7+label)
                x=rng.normal(0,.65,(12,len(channels)))
                x[3:,0]+=label*.65
                x[3:,1]+=(label==2)*.8
                x[3:,2+label]+=2
                truth=(0,)*3+(label,)*9
                episode=Episode(tuple(range(12)),channels,tuple(map(tuple,x)))
                groups[role].append(FixtureEpisode(seed,episode,truth))
    validate_partitions(groups)
    return groups

def validate_partitions(groups):
    if set(groups)!={"train","development","calibration","test"}:
        raise ValueError("four partitions required")
    seen=set()
    for role, episodes in groups.items():
        ids={e.seed for e in episodes}
        if not ids or seen & ids:
            raise ValueError("empty seed partition or overlap")
        seen |= ids
        if any(len(e.truth)!=len(e.episode.times) for e in episodes):
            raise ValueError("truth length mismatch")

def _hypothetical(observation, channel, value):
    """Counterfactual candidate only; cannot modify the real replay."""
    frame=observation.history[-1]
    i=observation.channels.index(channel)
    values=list(frame.values); mask=list(frame.revealed)
    values[i]=float(value);mask[i]=True
    return Observation(observation.channels,observation.history[:-1]+
        (Frame(frame.time,tuple(values),tuple(mask)),),observation.costs,
        tuple(c for c in observation.available if c!=channel),observation.remaining_budget)

class ObservedModels:
    def __init__(self, channels, initial):
        self.channels=tuple(channels); self.initial=tuple(initial)
        self.paid=tuple(c for c in channels if c not in initial)

    @staticmethod
    def _features(obs, temporal=True):
        # Current-frame only versus causal history. Both retain explicit masks.
        return masked_features(obs,window=6 if temporal else 1)

    @classmethod
    def fit(cls, episodes, *, excluded, initial=("s0","s1")):
        if not episodes:
            raise ValueError("empty fit")
        excluded_ids={ep.seed for ep in excluded}
        if {ep.seed for ep in episodes}&excluded_ids:
            raise ValueError("seed overlap")
        train_only(pd.DataFrame({"seed":[ep.seed for ep in episodes]}), excluded_ids,col="seed")
        model=cls(episodes[0].episode.channels,initial)
        check_inputs(model.channels,allowed=frozenset(("s0","s1","p0","p1","p2")))
        X=[]; C=[]; labels=[]; F={c:[] for c in model.paid};Y={c:[] for c in model.paid}
        for e in episodes:
            if e.episode.channels!=model.channels: raise ValueError("channel schema mismatch")
            replay=Replay(e.episode,initial,{c:1 for c in model.paid},budget=len(e.truth)*len(model.paid))
            rng=np.random.default_rng(e.seed)
            for k,y in enumerate(e.truth):
                obs=replay.snapshot()
                for c in model.paid:
                    val=e.episode.values[k][model.channels.index(c)]
                    if val is not None:
                        F[c].append(model._features(obs))
                        Y[c].append(val)
                for c in model.paid:
                    if rng.random()<.5:
                        replay.acquire(c)
                obs=replay.snapshot();X.append(model._features(obs));C.append(model._features(obs,False));labels.append(y)
                if k+1<len(e.truth):replay.advance()
        def classifier(x):
            return make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,random_state=0)).fit(x,labels)
        model.temporal=classifier(X);model.current=classifier(C)
        model.forecasters={}
        for c in model.paid:
            reg=make_pipeline(StandardScaler(),Ridge(alpha=2)).fit(F[c],Y[c])
            residual=np.asarray(Y[c])-reg.predict(F[c])
            model.forecasters[c]=(reg,float(np.std(residual)))
        return model

    def posterior(self, obs, temporal=True):
        m=self.temporal if temporal else self.current
        return m.predict_proba(self._features(obs,temporal)[None,:])[0]

    def choice(self, obs, policy, rng, incumbent):
        feasible=obs.available
        if policy=="none" or not feasible:return None
        if policy=="fixed":return feasible[0]
        if policy=="random":return feasible[int(rng.integers(len(feasible)))]
        if policy not in {"entropy","utility"}:raise ValueError("unknown policy")
        if incumbent is None:incumbent=int(np.argmax(self.posterior(obs)))
        def score(c):
            reg,sd=self.forecasters[c]
            mu=float(reg.predict(self._features(obs)[None,:])[0])
            vals=[]
            for v in (mu-sd,mu,mu+sd):
                p=self.posterior(_hypothetical(obs,c,v))
                if policy=="entropy":vals.append(float(np.sum(p*np.log(np.maximum(p,1e-15)))))
                else:vals.append(max(0.,float(np.max(p)-2*p[incumbent])))
            return np.mean(vals)/dict(obs.costs)[c]
        return max(feasible,key=score)

def simulate(e, model, *, policy, budget, threshold=0., temporal=True):
    """One query opportunity per frame, same unit costs, decision from revealed inputs."""
    replay=Replay(e.episode,model.initial,{c:1 for c in model.paid},budget=budget)
    rng=np.random.default_rng(e.seed)
    committed=None; trace=[]; flips=0; corrections=0; correct=0
    for i,y in enumerate(e.truth):
        obs=replay.snapshot()
        initial=int(np.argmax(model.posterior(obs,temporal)))
        if committed is None:committed=initial
        query=model.choice(obs,policy,rng,committed)
        if query is not None:replay.acquire(query)
        obs=replay.snapshot()
        p=model.posterior(obs,temporal);candidate=int(np.argmax(p))
        prior=committed
        utility=float(p[candidate]-2*p[prior])
        changed=candidate!=prior and utility>=threshold
        if changed:committed=candidate
        flips+=int(changed and prior==y and committed!=y)
        corrections+=int(changed and prior!=y and committed==y)
        correct+=int(committed==y)
        trace.append({"step":i,"query":query,"initial":initial,"diagnosis":committed,
                      "action":"revise" if changed else "retain","estimated_utility":utility,
                      "remaining_budget":obs.remaining_budget})
        if i+1<len(e.truth):replay.advance()
    return {"seed":e.seed,"cost":float(budget-replay.snapshot().remaining_budget),
            "accuracy":correct/len(e.truth),"harm":bool(flips),"flips":flips,
            "corrections":corrections,"utility":(corrections-2*flips)/len(e.truth),"trace":trace}

def calibrate(records, *, alpha=.05,delta=.05):
    """Bonferroni exact bounds on seed-any-harm binary losses; fixture only here."""
    if not records or not 0<alpha<1 or not 0<delta<1:raise ValueError("invalid calibration")
    out={}; group_sets=[]
    for name, rows in records.items():
        by={}
        for row in rows:by[row["seed"]]=by.get(row["seed"],False) or bool(row["harm"])
        n=len(by);k=sum(by.values())
        if not n:raise ValueError("empty calibration")
        group_sets.append(set(by))
        upper=1. if k==n else float(beta.ppf(1-delta/len(records),k+1,n-k))
        out[name]={"groups":n,"harm_groups":k,"upper_bound":upper,"passes":upper<=alpha,
                   "mean_utility":float(np.mean([r["utility"] for r in rows]))}
    if any(g!=group_sets[0] for g in group_sets):raise ValueError("unmatched calibration groups")
    passing=[name for name,row in out.items() if row["passes"]]
    selected=max(passing,key=lambda name:out[name]["mean_utility"]) if passing else None
    return {"selected":selected,"candidates":out,"fallback":None if selected else "retain",
            "scientific_certificate":False}
