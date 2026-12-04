"""
MICoRe-KG Sachs benchmark scaffold.

This script deliberately separates data preparation from evaluation because
public Sachs releases differ in scale, discretization and condition encoding.

Required prepared CSV
---------------------
One row per cell with:
    Raf,Mek,Plcg,PIP2,PIP3,Erk,Akt,PKA,PKC,P38,Jnk,environment

Required condition manifest
---------------------------
environment,control_environment,target_nodes,evaluable
where target_nodes is a semicolon-separated list such as "Akt" or "PKC;P38".

Use directly manipulated measured proteins for primary target evaluation.
Mark ambiguous upstream/unmeasured interventions as evaluable=0.

The reference graph below follows a commonly used validated Sachs signalling
network in the bnlearn literature. Replace it only if the manuscript explicitly
uses a different published graph and cite that graph.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

NODES = ["Raf","Mek","Plcg","PIP2","PIP3","Erk","Akt","PKA","PKC","P38","Jnk"]
IDX = {n:i for i,n in enumerate(NODES)}

REFERENCE_EDGES = [
    ("PKC","PKA"),
    ("PKC","Raf"), ("PKA","Raf"),
    ("PKC","Mek"), ("PKA","Mek"), ("Raf","Mek"),
    ("Mek","Erk"), ("PKA","Erk"),
    ("Erk","Akt"), ("PKA","Akt"),
    ("PKC","P38"), ("PKA","P38"),
    ("PKC","Jnk"), ("PKA","Jnk"),
    ("Plcg","PIP3"),
    ("Plcg","PIP2"), ("PIP3","PIP2"),
]

def reference_adjacency():
    A = np.zeros((len(NODES),len(NODES)),dtype=int)
    for parent,child in REFERENCE_EDGES:
        A[IDX[child],IDX[parent]] = 1
    return A

def load_prepared(data_csv, manifest_csv):
    data = pd.read_csv(data_csv)
    manifest = pd.read_csv(manifest_csv)
    missing = set(NODES+["environment"]) - set(data.columns)
    if missing:
        raise ValueError(f"Data CSV is missing columns: {sorted(missing)}")
    return data, manifest

def validate_manifest(data, manifest):
    envs=set(data["environment"].unique())
    for _,r in manifest.iterrows():
        if r["environment"] not in envs:
            raise ValueError(f"Manifest environment {r['environment']} not in data")
        if pd.notna(r.get("control_environment")) and r["control_environment"] not in envs:
            raise ValueError(f"Control environment {r['control_environment']} not in data")
        if int(r.get("evaluable",1)):
            targets=[x for x in str(r["target_nodes"]).split(";") if x]
            bad=[x for x in targets if x not in IDX]
            if bad:
                raise ValueError(f"Unknown target nodes: {bad}")

def export_reference_graph(out_path):
    A=reference_adjacency()
    pd.DataFrame(A,index=NODES,columns=NODES).to_csv(out_path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True)
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--out-dir",default="sachs_micore_outputs")
    args=ap.parse_args()

    out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)

    data,manifest=load_prepared(args.data,args.manifest)
    validate_manifest(data,manifest)
    export_reference_graph(out/"sachs_reference_adjacency.csv")

    summary=manifest.copy()
    summary["n_samples"]=summary["environment"].map(data["environment"].value_counts())
    summary.to_csv(out/"validated_condition_manifest.csv",index=False)

    print("Prepared Sachs benchmark input")
    print("samples:",len(data))
    print("environments:",data["environment"].nunique())
    print("evaluable conditions:",int(summary["evaluable"].fillna(1).astype(int).sum()))
    print()
    print("NEXT:")
    print("Use MICoRe_KG's mechanism fitting + CIR routines with each manifest")
    print("control_environment as the matched residual anchor. Do not pool")
    print("biologically unmatched stimulus families without a sensitivity analysis.")

if __name__=="__main__":
    main()
