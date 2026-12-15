from pathlib import Path
import itertools, json, tarfile, hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "analysis_tables"
OUT.mkdir(exist_ok=True)
j = pd.read_csv(DATA/"protected_jobs.csv")
g = pd.read_csv(DATA/"protected_groups.csv")
keys = ["architecture","free","seed","condition","budget","model"]
assert len(j)==360 and not j.duplicated(keys).any()
assert len(g)==18000 and not g.duplicated(["task","group"]).any()
assert set(g.group)==set(range(451,501))
assert (j.final_cost==j.budget).all()
with tarfile.open(DATA/"micore_v6_confirm_metrics.tar.gz","r:gz") as t:
    files = {m.name.removeprefix("./"):t.extractfile(m).read() for m in t if m.isfile()}
manifest=next(k for k in files if k.endswith("METRICS_SHA256SUMS"))
for line in files[manifest].decode().splitlines():
    sha,path=line.split(maxsplit=1)
    assert hashlib.sha256(files[path.lstrip("*").removeprefix("./")]).hexdigest()==sha
rows=[]
for r in j.itertuples(index=False):
    m=json.loads(files[r.task+"/metrics.json"])
    assert abs(m["final_accuracy"]-r.final_accuracy)<1e-12
    assert abs(m["mean_accuracy"]-r.trajectory_accuracy)<1e-12
    assert abs(m["early_accuracy"]-r.early_accuracy)<1e-12
    assert m["final_cost"]==r.final_cost
    for gr in g[g.task==r.task].itertuples(index=False):
        for k in ("final","trajectory","early"):
            assert abs(m["groups"][str(gr.group)][k]-getattr(gr,k))<1e-12
    rows.append(dict(task=r.task,model=r.model,budget=r.budget,condition=r.condition,architecture=r.architecture,free=r.free,seed=r.seed,
                     nominal_false_alarm=m["nominal_false_alarm_trajectory"],prefault_false_alarm=m["prefault_false_alarm"],
                     episode_detected=m["fault_detected_fraction"],forecast_nll=m["forecast_next_checkpoint"]["gaussian_nll"],
                     forecast_coverage=m["forecast_next_checkpoint"]["nominal_95_coverage"]))
diag=pd.DataFrame(rows)
diag.to_csv(OUT/"protected_diagnostics_per_job.csv",index=False)
diag.groupby(["budget","condition","model"],as_index=False).mean(numeric_only=True).drop(columns=["free","seed"]).to_csv(OUT/"protected_diagnostics_summary.csv",index=False)
config=j.groupby(["architecture","free","condition","budget","model"],as_index=False)[["final_accuracy","trajectory_accuracy","early_accuracy","final_cost"]].mean()
config.to_csv(OUT/"protected_configuration_means.csv",index=False)
seed=j.groupby(["architecture","free","seed","budget","model"],as_index=False)[["final_accuracy","trajectory_accuracy","early_accuracy"]].mean()
seed.to_csv(OUT/"protected_seed_means.csv",index=False)
group=g.merge(j[keys+["task"]],on="task",validate="many_to_one")
grp=group.groupby(["group","budget","condition","model"],as_index=False)[["final","trajectory","early"]].mean()
tails=grp.groupby(["budget","condition","model"]).final.agg(mean="mean",minimum="min",p10=lambda a:a.quantile(.1),median="median",p90=lambda a:a.quantile(.9),maximum="max").reset_index()
tails.to_csv(OUT/"protected_group_tails.csv",index=False)
paired=j.pivot(index=["architecture","free","seed","condition","model"],columns="budget",values="final_accuracy").reset_index()
paired["delta"]=paired[5]-paired[0]
eps=1e-12
def stats(x):return pd.Series(dict(n=len(x),mean=x.mean(),median=x.median(),minimum=x.min(),maximum=x.max(),wins=int((x>eps).sum()),ties=int((abs(x)<=eps).sum()),losses=int((x<-eps).sum())))
paired.groupby(["condition","model"])["delta"].apply(stats).unstack().reset_index().to_csv(OUT/"protected_acquisition_pairs.csv",index=False)
compare=j[j.budget==5].pivot(index=["architecture","free","seed","condition"],columns="model",values="final_accuracy").reset_index()
compare["route_minus_drift"]=compare.route-compare.drift
compare["drift_minus_clean"]=compare.drift-compare.clean
compare.groupby("condition")[["route_minus_drift","drift_minus_clean"]].agg(["mean","min","max"]).to_csv(OUT/"protected_model_contrasts.csv")
compare.groupby("condition")["route_minus_drift"].apply(stats).unstack().reset_index().to_csv(OUT/"protected_routing_pairs.csv",index=False)
frozen=json.loads((DATA/"FROZEN_PROTOCOL.json").read_text())
thresholds=[.05,.15,.30,.50,.80,1.20]
gate=[]
for e in frozen["entries"]:
    a=np.array([e["gate_scores"][str(i)] for i in range(6)])
    selected=thresholds.index(e["threshold"])
    assert selected==int(np.argmax(a))
    others=np.delete(a,selected)
    gate.append(dict(architecture=e["kind"],free=e["f"],seed=e["seed"],threshold=e["threshold"],selected_accuracy=a[selected],runner_up=others.max(),margin=a[selected]-others.max(),**{f"score_{t}":v for t,v in zip(thresholds,a)}))
pd.DataFrame(gate).to_csv(OUT/"frozen_gate_grid.csv",index=False)
print("Verified 360 job metrics and 18,000 paired group records; wrote",len(list(OUT.glob("*.csv"))),"tables.")
