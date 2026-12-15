#!/usr/bin/env python3
"""Post-hoc dataset integrity audit. No protected retuning or model fitting."""
import argparse, ast, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hydraulic", type=Path, required=True)
    args=parser.parse_args()
    run=json.loads((ROOT/"evidence/run.json").read_text())
    assert sha(args.hydraulic)==run["physical_source"], "Hydraulic archive is not the original source"
    # Execute only the preserved loader, not the GPU training module.
    src=ROOT/"source/MICoRe_FUSE_V5_MEGA/v5.py"
    tree=ast.parse(src.read_text())
    loader=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="hydraulic")
    ns={"np":np,"zipfile":zipfile,"io":io,"Path":Path}
    exec(compile(ast.Module(body=[loader],type_ignores=[]),str(src),"exec"),ns)
    sets=ns["hydraulic"](args.hydraulic)
    train,test=sets[0][1:]
    assert train["x"].shape==(1425,60,14) and test["x"].shape==(780,60,14)
    assert len(set(train["group"]))==146 and len(set(test["group"]))==48
    assert not set(train["group"])&set(test["group"])
    assert train["channels"]==["PS1","PS2","PS3","PS4","PS5","PS6","EPS1","FS1","FS2","TS1","TS2","TS3","TS4","VS1"]
    def hashes(x):
        return [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in x]
    a,b=hashes(train["x"]),hashes(test["x"])
    tuples_train=list(zip(*(tr["y"].tolist() for _,tr,te in sets)))
    tuples_test=list(zip(*(te["y"].tolist() for _,tr,te in sets)))
    common=set(tuples_train)&set(tuples_test)
    out={"scope":"post-hoc descriptive source audit; not independent model validation",
         "archive_sha256":sha(args.hydraulic),"loader_sha256":sha(src),
         "train_cycles":len(a),"test_cycles":len(b),"train_blocks":146,"test_blocks":48,
         "cross_split_exact_cycle_matches":sum(h in set(a) for h in b),
         "distinct_condition_combinations_train":len(set(tuples_train)),
         "distinct_condition_combinations_test":len(set(tuples_test)),
         "condition_combinations_shared":len(common),
         "test_cycles_with_seen_condition_combination":sum(x in common for x in tuples_test),
         "per_task":{}}
    for name,tr,te in sets:
        # Label-only contingency probe, deliberately not a deployable model.
        # Predict target from the other three ground-truth condition labels.
        k=[n for n,_,_ in sets].index(name)
        from collections import Counter,defaultdict
        table=defaultdict(Counter)
        for row in tuples_train:
            table[row[:k]+row[k+1:]][row[k]]+=1
        majority=Counter(tr["y"]).most_common(1)[0][0]
        preds=[table[row[:k]+row[k+1:]].most_common(1)[0][0] if row[:k]+row[k+1:] in table else majority for row in tuples_test]
        out["per_task"][name]={"classes":tr["classes"],"train_support":np.bincount(tr["y"]).tolist(),
            "test_support":np.bincount(te["y"]).tolist(),"label_only_probe_accuracy":float(np.mean(np.array(preds)==te["y"])),
            "warning":"Other component ground-truth labels are unavailable at deployment; this is only a co-condition confounding diagnostic."}
    splits=json.loads((REPO/"results/protocol/splits.json").read_text())
    ch=splits["chambers"]
    assert not set(ch["development"])&set(ch["test"])
    rec=splits["liuice"]["recordings"]
    classes={v["class"] for n,v in rec.items() if n.startswith("ftp75")}
    w=[n for n,v in rec.items() if n.startswith("wltp") and v["class"] in classes]
    f=[n for n,v in rec.items() if n.startswith("ftp75") and v["class"] in classes]
    assert len(w)==20 and len(f)==19 and not set(w)&set(f)
    ids=[set(run[k]) for k in ("fit","gate","dev","confirmation_ids")]
    import itertools
    assert all(not (a&b) for a,b in itertools.combinations(ids,2))
    out["physical_recording_ids"]={"chambers_fit":len(ch["development"]),"chambers_test":len(ch["test"]),"liuice_fit":len(w),"liuice_test":len(f)}
    out["tep_numeric_id_disjointness"]=True
    out["tep_cross_fault_rng_independence"]="not established by numeric IDs"
    print(json.dumps(out,indent=2))
    print("AUDIT COMPLETE: split and raw-cycle integrity checks; see descriptive confounding indicators.")
if __name__=="__main__":
    main()
