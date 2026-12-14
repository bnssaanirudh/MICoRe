#!/usr/bin/env python3
"""Regenerate selected protected final-accuracy contrasts from archived group metrics.
Requires numpy and pandas. Run from any directory. These are descriptive intervals,
not external-validation confidence intervals or multiplicity-adjusted tests.
"""
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent/"data"
pg=pd.read_csv(P/"protected_groups.csv")
pj=pd.read_csv(P/"protected_jobs.csv")
assert len(pj)==360 and len(pg)==18000
assert set(pg.group)==set(range(451,501))
assert pg.groupby("task").group.nunique().eq(50).all()
assert not pg.duplicated(["task","group"]).any()
a=pg.merge(pj[["task","model","budget","condition","free","architecture","seed"]],on="task",validate="many_to_one")
g=a[a.budget==5].groupby(["group","model","condition"]).final.mean().unstack("model")
rng=np.random.default_rng(2026)
rows=[]
for label,df,m1,m0 in [
    ("Drift vs clean, drift condition",g.xs("drift",level="condition"),"drift","clean"),
    ("Route vs clean, all conditions",g.groupby("group").mean(),"route","clean"),
    ("Route vs drift, clean condition",g.xs("clean",level="condition"),"route","drift"),
    ("Route vs drift, all conditions",g.groupby("group").mean(),"route","drift")]:
    d=(df[m1]-df[m0]).to_numpy()*100
    assert len(d)==50
    b=d[rng.integers(0,len(d),(20000,len(d)))].mean(axis=1)
    lo,hi=np.quantile(b,[.025,.975])
    rows.append(dict(contrast=label,mean_pp=d.mean(),lower_95_pp=lo,upper_95_pp=hi,n_numeric_groups=50))
table=pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(P/"manuscript_selected_contrasts.csv",index=False)
