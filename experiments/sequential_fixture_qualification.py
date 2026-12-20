"""Run deterministic synthetic engineering qualification, never a paper result."""
import argparse,json,hashlib,platform
from pathlib import Path
import numpy as np
from micore_fuse.provenance import provenance
from micore_fuse.acquisition.sequential import fixture_partitions,ObservedModels,simulate,calibrate
from micore_fuse.acquisition.graph_forecast import run_ablations
ROOT=Path(__file__).resolve().parents[1]

def run():
    groups=fixture_partitions()
    m=ObservedModels.fit(groups["train"],excluded=groups["development"]+groups["calibration"]+groups["test"])
    dev=groups["development"]
    # Matched budget on fixture development; no holdout tuning.
    def aggregate(rows):
        return {k:float(np.mean([r[k] for r in rows])) for k in ["cost","accuracy","harm","utility"]}
    dev_metrics={}
    for p in ["none","fixed","random","entropy","utility"]:
        dev_metrics[p]=aggregate([simulate(e,m,policy=p,budget=4) for e in dev])
    baseline={k:aggregate([simulate(e,m,policy="fixed",budget=4,temporal=t) for e in dev])
                     for k,t in [("current_only",False),("temporal",True)]}
    thresholds=[0.,.1,.2,.4,.6]
    records={f"{t:.1f}":[simulate(e,m,policy="utility",budget=4,threshold=t) for e in groups["calibration"]] for t in thresholds}
    cal=calibrate(records,alpha=.05,delta=.05)
    # Inadequate fixture sample size should fail closed; evaluate retain fallback only.
    if cal["selected"] is None:
        final=aggregate([simulate(e,m,policy="none",budget=0,threshold=float("inf")) for e in groups["test"]])
    else:
        final=aggregate([simulate(e,m,policy="utility",budget=4,threshold=float(cal["selected"])) for e in groups["test"]])
    prov=provenance(root=ROOT)
    prov["extension_protocol_sha256"]=hashlib.sha256((ROOT/"docs/qualification_2026-12-20.md").read_bytes()).hexdigest()
    return {"status":"engineering_only_not_paper_evidence","provenance":prov,"python":platform.python_version(),
        "seed_counts":{k:len({e.seed for e in v}) for k,v in groups.items()},
        "development_policy_comparison":dev_metrics,"masked_baseline_comparison":baseline,
        "fixture_calibration":cal,"locked_fixture_test":final,
        "temporal_graph_world_model":run_ablations(groups["train"],dev)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+"\n")
