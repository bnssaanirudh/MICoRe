#!/usr/bin/env python3
"""Verify evidence and reproduce V6 protected tables, with no GPU required."""
import argparse, csv, hashlib, io, itertools, json, pathlib, re, statistics, tarfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def sha(b): return hashlib.sha256(b).hexdigest()
def archive_bytes(p):
    if p.is_file():
        return p.read_bytes()
    parts=p.with_name(p.name+".parts")
    if parts.is_dir():
        layout=json.loads((p.parent/"public_archive_layout.json").read_text())[p.name]
        assert layout["storage"]=="ordered_parts"
        raw=[]
        for name,expected in sorted(layout["parts"].items()):
            b=(parts/name).read_bytes()
            assert sha(b)==expected, name
            raw.append(b)
        assert set(x.name for x in parts.iterdir())==set(layout["parts"])
        data=b"".join(raw)
        assert sha(data)==layout["original_sha256"], p.name
        return data
    return None

def read_archive(p):
    raw=archive_bytes(p)
    if raw is not None:
        with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
            return {m.name:t.extractfile(m).read() for m in t if m.isfile()}
    d=p.parent/"decoded"/p.name.removesuffix(".tar.gz")
    assert d.is_dir(), f"Missing evidence: {p}"
    return {"./"+f.relative_to(d).as_posix():f.read_bytes() for f in d.rglob("*") if f.is_file()}
def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def audit():
    e=ROOT/"evidence"
    inv=json.loads((e/"archive_inventory.json").read_text())
    for name,m in inv.items():
        p=e/name
        raw=archive_bytes(p)
        if raw is not None:
            assert sha(raw)==m["sha256"],name
            # Check complete metrics manifests where present. V1's derived
            # archive intentionally omits files listed by the original manifest.
            if name.startswith(("micore_v3_1_","micore_v4_","micore_v5_","micore_v6_")):
                files=read_archive(p)
                lines=files["./METRICS_SHA256SUMS"].decode().splitlines()
                for line in lines:
                    h,rel=line.split(maxsplit=1)
                    assert sha(files[rel.strip()])==h, (name,rel)
            print("Verified original archive:",name)
        else:
            decoded=e/"decoded"/name.removesuffix(".tar.gz")
            assert decoded.is_dir(),name
            layout_path=e/"public_archive_layout.json"
            if layout_path.is_file():
                layout=json.loads(layout_path.read_text()).get(name)
                if layout and layout["storage"]=="decoded_json_subset":
                    for rel,expected in layout["files"].items():
                        assert sha((decoded/rel).read_bytes())==expected,rel
                    print("Verified public CPU JSON subset; original archive retained privately:",name)
                    continue
            print("Original compressed archive not in clone; decoded evidence present:",name)
    cf=read_archive(e/"micore_v6_confirm_metrics.tar.gz")
    ex=read_archive(e/"micore_v6_explore_metrics.tar.gz")
    for fs,count in [(cf,3769),(ex,3049)]:
        lines=fs["./METRICS_SHA256SUMS"].decode().splitlines()
        assert len(lines)==count
        for line in lines:
            h,name=line.split(maxsplit=1);assert sha(fs[name.strip()])==h,name
    f=json.loads(cf["./FROZEN_PROTOCOL.json"])
    assert cf["./FROZEN_PROTOCOL.json"]==ex["./FROZEN_PROTOCOL.json"]==(e/"FROZEN_PROTOCOL.json").read_bytes()
    assert sha(cf["./run.json"])==f["run_sha"]
    assert f["ids"]==list(range(451,501))
    assert len(f["entries"])==12 and sum(len(x["hashes"]) for x in f["entries"])==24
    run=json.loads(cf["./run.json"])
    assert sha((ROOT/"source/MICoRe_FUSE_V6/v6.py").read_bytes())==run["code"]
    ids=[set(run[k]) for k in ["fit","gate","dev","confirmation_ids"]]
    assert all(not (a&b) for a,b in itertools.combinations(ids,2))
    ledger=json.loads(cf["./ledger.json"])
    complete={x["task"] for x in ledger if x["status"]=="complete"}
    assert len(complete)==1873
    complete_ex={x["task"] for x in json.loads(ex["./ledger.json"]) if x["status"]=="complete"}
    assert len(complete_ex)==1513 and complete_ex<=complete
    stable=[n for n in ex if n.count("/")>=2]
    assert all(ex[n]==cf[n] for n in stable)
    rx=re.compile(r"confirm_(clean|drift|route)_f(8|16)_(tcn|transformer)_s(11|23|47)_protected_u0_(fixed|entropy)_b(0|5)_(clean|noise03|drop30|outage30|drift)")
    rows=[];groups=[]
    for task in sorted(t for t in complete if t.startswith("confirm_")):
        a=rx.fullmatch(task);assert a,task
        model,free,arch,seed,policy,budget,cond=a.groups()
        m=json.loads(cf["./"+task+"/metrics.json"])
        assert sorted(map(int,m["groups"]))==f["ids"]
        assert m["final_cost"]==int(budget)
        rows.append(dict(task=task,model=model,free=int(free),architecture=arch,seed=int(seed),policy=policy,budget=int(budget),condition=cond,final_accuracy=m["final_accuracy"],trajectory_accuracy=m["mean_accuracy"],early_accuracy=m["early_accuracy"],final_cost=m["final_cost"]))
        for g,gm in m["groups"].items():groups.append(dict(task=task,group=int(g),**gm))
    expected=set(itertools.product(["clean","drift","route"],[8,16],["tcn","transformer"],[11,23,47],[0,5],["clean","noise03","drop30","outage30","drift"]))
    assert {(x["model"],x["free"],x["architecture"],x["seed"],x["budget"],x["condition"]) for x in rows}==expected
    assert len(rows)==360 and len(groups)==18000
    agg=[]
    for budget,cond,model in itertools.product([0,5],["clean","noise03","drop30","outage30","drift","all"],["clean","drift","route"]):
        rr=[x for x in rows if x["budget"]==budget and x["model"]==model and (cond=="all" or x["condition"]==cond)]
        agg.append(dict(budget=budget,condition=cond,model=model,n=len(rr),final_accuracy=statistics.mean(x["final_accuracy"] for x in rr),trajectory_accuracy=statistics.mean(x["trajectory_accuracy"] for x in rr),final_cost=statistics.mean(x["final_cost"] for x in rr)))
    for filename,data in [("protected_jobs.csv",rows),("protected_groups.csv",groups),("protected_summary.csv",agg)]:
        write_csv(ROOT/"tables"/filename,data)
    print("PASS: archive hashes, internal manifests, split IDs, source hash, 1873 jobs, 360 protected combinations, 18000 group records, %d unchanged exploratory files"%len(stable))
    print("Scope: compact evidence only; actual checkpoint and raw trace files not present.")
if __name__=="__main__": audit()
