"""Read-only audit of supplied notebook evidence. Writes compact evidence and derived tables.
Usage: python ... --input upload --output results/paper1
No model fitting, no raw data, no alteration of frozen results.
"""
import argparse, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

NAMES={"A":"c59821328a0073b9_evidence.zip","B":"a4c1ce50b101a63f_evidence.zip","C":"1ed6003ddb040eb6_evidence.zip","D":"fb3e4ea905299343_evidence.zip"}
def write_json(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
def sha(b):return hashlib.sha256(b).hexdigest()
def open_archive(path):
    z=zipfile.ZipFile(path);assert z.testzip() is None
    m=json.loads(z.read("evidence_sha256.json"))
    assert all(sha(z.read(k))==v for k,v in m.items())
    receipts={}
    for n in z.namelist():
        if n.endswith("/done.json"):
            r=json.loads(z.read(n));assert all(sha(z.read(n.rsplit("/",1)[0]+"/"+k))==v for k,v in r.items());receipts[n]=r
    return z,m,receipts
def df(z,n):return pd.read_csv(io.BytesIO(z.read(n)))
def j(z,n):return json.loads(z.read(n))
def counts(x,beta):
    assert ((x.c+x.h<=x.a)&(x.a<=x.n)&(x.c>=0)&(x.h>=0)&(x.n>0)).all()
    assert np.allclose(x.utility,(x.c-beta*x.h)/x.n)
    assert np.allclose(x.flip_rate,x.h/x.n)
    assert np.allclose(x.correction_rate,x.c/x.n)
    assert np.allclose(x.override_rate,x.a/x.n)
    assert np.array_equal(x.harm.to_numpy(),(x.h>0).astype(int).to_numpy())
def verify_b(z):
    cal,test,curve,summary=[df(z,n) for n in ("calibration_run_grid.csv","test_run_metrics.csv","calibration_curve.csv","test_selected_summary.csv")]
    freeze,select,complete=[j(z,n) for n in ("development_freeze.json","selection_before_test.json","completion.json")]
    assert complete["mode"]=="retrospective" and not complete["prospective_certificate"]
    assert select["freeze_sha256"]==sha(z.read("development_freeze.json")) and select["cal_grid_sha256"]==sha(z.read("calibration_run_grid.csv"))
    assert complete["selection_sha256"]==sha(z.read("selection_before_test.json")) and complete["test_summary_sha256"]==sha(z.read("test_selected_summary.csv"))
    assert j(z,"calibration_checkpoint.json")["sha256"]==sha(z.read("calibration_run_grid.csv"))
    assert j(z,"test_checkpoint.json")["runs"]==sha(z.read("test_run_metrics.csv"))
    assert j(z,"test_checkpoint.json")["summary"]==sha(z.read("test_selected_summary.csv"))
    for x,ids,groups in [(cal,range(101,201),["gate","grid_index"]),(test,range(1,101),["gate","alpha","procedure"])]:
        counts(x,2);assert set(x.seed)==set(ids) and not x.duplicated(groups+["seed","fault"]).any()
        assert x.groupby(groups+["seed"]).size().eq(18).all()
    assert len(cal)==144000 and len(test)==43200 and len(curve)==240 and len(summary)==24
    assert not j(z,"prefix_audit_all.json")["cross_or_within_seed_collisions"]
    for (g,i),r in cal.groupby(["gate","grid_index"]):
        for v in curve[(curve.gate==g)&(curve["index"]==i)].itertuples():
            n=100;a=v.alpha;loss=r.harm.mean();b=min(loss,a)
            kl=-math.log(1-a) if b==0 else b*math.log(b/a)+(1-b)*math.log((1-b)/(1-a))
            p=min(math.exp(-n*kl),math.e*binom.cdf(math.ceil(n*loss-1e-12),n,a),1.)
            assert abs(p-v.p_hb)<1e-10 and abs(loss-v.mean_seed_harm)<1e-10 and r.harm.sum()==v.harmed_runs
    for rec in select["decisions"]:
        p=curve[(curve.gate==rec["gate"])&(curve.alpha==rec["alpha"])].sort_values("index").p_hb.tolist()
        i=next((k-1 for k,v in enumerate(p) if v>rec["delta"]),len(p)-1);assert i==rec["index"]
        r=test[(test.gate==rec["gate"])&(test.alpha==rec["alpha"])&(test.procedure==rec["procedure"])]
        q=summary[(summary.gate==rec["gate"])&(summary.alpha==rec["alpha"])&(summary.procedure==rec["procedure"])].iloc[0]
        assert r.harm.sum()==q.harmed_runs and len(r)==q.n_test_runs
        for metric in ["harm","utility","flip_rate","correction_rate","override_rate"]:assert abs(r[metric].mean()-q[metric])<1e-10
        if i<0:assert r.a.sum()==0
        else:assert rec["threshold"]==freeze["thresholds"][rec["gate"]][i]
    return {"metric_records":len(cal)+len(test),"operating_points":80,"calibration_tests":240,"selected_outcomes":24,"eligible_pairs":len(freeze["eligible_pairs"])}
def verify_cd(z,letter,receipts):
    x=df(z,"all_run_metrics.csv");counts(x,x.beta)
    splits={n.removesuffix("_split.json"):j(z,n) for n in z.namelist() if n.endswith("_split.json")}
    assert len(receipts)==(8 if letter=="C" else 20)==j(z,"completion.json")["completed_shards"]
    ids=[]
    for s,p in splits.items():
        assert set(p["test"]["recording_ids"]).isdisjoint(sum([p[k]["recording_ids"] for k in ("fit","gate","threshold")],[]))
        if letter=="D":
            combined=sum([v["recording_ids"] for v in p.values()],[])
            assert len(combined)==len(set(combined))==41;ids+=p["test"]["recording_ids"]
    if letter=="D":assert sorted(ids)==list(range(41))
    for (sh,m,b,r),g in x.groupby(["shard","method","beta","regime"]):
        p=splits[sh.rsplit("_",1)[0]];assert set(g.seed)==set(p["test"]["recording_ids"]) and g.n.sum()==p["test"]["rows"]
    return x,splits,{"metric_records":len(x),"shards":len(receipts),"test_recordings":20 if letter=="C" else 41,"test_observations":20000 if letter=="C" else sum(p["test"]["rows"] for p in splits.values())}
def main(input_dir,out):
    out.mkdir(parents=True,exist_ok=True);audit={};acc=[];util=[]
    for L,name in NAMES.items():
        path=input_dir/name;z,manifest,receipts=open_archive(path);d=out/f"notebook_{L.lower()}";d.mkdir(exist_ok=True)
        audit[L]={"archive":name,"sha256":hashlib.file_digest(path.open("rb"),"sha256").hexdigest(),"manifest_entries_verified":len(manifest),"shard_receipts_verified":len(receipts)}
        if L=="A":
            x=df(z,"all_run_metrics.csv");counts(x,x.beta);assert len(receipts)==20 and len(x)==558000
            audit[L].update(metric_records=len(x),shards=20,test_recordings=50)
            c=df(z,"classifier_metrics.csv")
            for (family,head),r in c.groupby(["family","head"]):acc.append(dict(notebook=L,family=family,head=head,accuracy=r.accuracy.mean(),estimand="equal_fold"))
            continue
        common=["completion.json","evidence_sha256.json"]
        if L=="B":
            audit[L].update(verify_b(z));common+=["development_freeze.json","selection_before_test.json","calibration_checkpoint.json","test_checkpoint.json","prefix_audit_all.json","prefix_audit_cal.json","calibration_curve.csv","test_selected_summary.csv","test_faultwise.csv","zero_loss_sample_planning.csv"]
        else:
            x,splits,details=verify_cd(z,L,receipts);audit[L].update(details)
            common+=["provenance.json","classifier.csv"]+[n for n in z.namelist() if n.endswith("_split.json")]
            write_json(d/"shard_receipts.json",receipts)
            # Preserve exact exported beta=2 matched-rate summaries and anchors, plus run-level counts supporting contrasts.
            r=df(z,"recording_bootstrap.csv")
            r[(r.beta==2)&r.regime.isin(["matched_dev_B3","unconditional"])].to_csv(d/"recording_bootstrap_beta2.csv",index=False)
            x[(x.beta==2)&x.regime.isin(["matched_dev_B3","unconditional"])].to_csv(d/"run_metrics_beta2.csv",index=False)
            t=df(z,"thresholds.csv");t[t.beta==2].to_csv(d/"thresholds_beta2.csv",index=False)
            c=df(z,"classifier.csv");c=c[c.calibration=="raw"].copy();c["family"]=c.shard.str.rsplit("_",n=1).str[-1];c["split"]=c.shard.str.rsplit("_",n=1).str[0];c["n"]=c.split.map({k:p["test"]["rows"] for k,p in splits.items()})
            for (family,head),r in c.groupby(["family","head"]):
                acc.append(dict(notebook=L,family=family,head=head,accuracy=np.average(r.accuracy,weights=r.n) if L=="D" else r.accuracy.mean(),estimand="pooled_window" if L=="D" else "equal_profile"))
            p=x[(x.beta==2)&(x.regime=="matched_dev_B3")].copy();p["weighted"]=p.utility*p.n
            g=p.groupby(["split","family","method","seed"]).agg(weighted=("weighted","sum"),n=("n","sum")).reset_index();g["u"]=g.weighted/g.n
            for (family,method),r in g.groupby(["family","method"]):util.append(dict(notebook=L,family=family,method=method,utility=r.u.mean(),estimand="equal_recording_profile" if L=="C" else "equal_recording_oof"))
        for n in common:(d/n).write_bytes(z.read(n))
    audit["total_metric_records"]=sum(audit[L]["metric_records"] for L in NAMES);assert audit["total_metric_records"]==902480
    write_json(out/"consolidated_audit.json",audit)
    pd.DataFrame(acc).to_csv(out/"consolidated_accuracy.csv",index=False)
    pd.DataFrame(util).to_csv(out/"consolidated_utility_beta2.csv",index=False)
    print(json.dumps(audit,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();main(a.input,a.output)
