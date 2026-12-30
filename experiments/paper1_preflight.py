"""Read-only Paper 1 evidence checks and vector-figure export.

No model fitting, raw records, tuning, or replacement of frozen outputs.
Run: python experiments/paper1_preflight.py
Requires numpy, scipy, matplotlib. Figures go into the CEP candidate folder.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/amd_2026_12/submission/cep"
def read(path):
    return json.loads((ROOT / "results" / path).read_text())

def close(a, b, tol=1e-10):
    assert math.isclose(a, b, rel_tol=0, abs_tol=tol), (a, b)

def main():
    splits = read("protocol/splits.json")
    ch = splits["chambers"]
    assert len(ch["development"]) == 29 and len(ch["test"]) == 20
    assert not set(ch["development"]) & set(ch["test"])
    assert len(splits["liuice"]["recordings"]) == 41
    for name, counts, eligible in [
        ("chambers", (10515, 7341, 1370, 1804), 52),
        ("liuice", (15173, 5040, 5941, 4192), 10),
    ]:
        a = read(f"phase3/{name}_audit.json")
        rows = a["pairs"]
        assert tuple(sum(p[k] for p in rows) for k in ("events","corrections","flips","neutral")) == counts
        assert all(p["events"] == p["corrections"]+p["flips"]+p["neutral"] for p in rows)
        assert all(p["eligible"] == (p["events"] >= 20 and p["recordings"] >= 2) for p in rows)
        assert sum(p["eligible"] for p in rows) == eligible
    held = read("phase6/test_chambers_heldout.json")["chambers_test_heldout"]
    assert (held["recordings"], held["pairs_scored"], held["events_scored"]) == (20,52,6060)
    assert held["comparator"] == "G1+" and not held["primary_endpoint"]["supported"]
    harm = read("phase6/harm_chambers.json")["harm"]
    for gate in ("B1","B3","G1+","G3"):
        h = harm["B1 (always fuse)" if gate == "B1" else gate]
        v = held["gates"][gate]["beta=2"]
        u = np.array(held["gates"][gate]["per_recording_utility"])
        close(u.mean(),v["utility"])
        close((v["corrections_accepted"]-2*v["flips_accepted"])/20000,v["utility"])
        close(sum(h["per_recording_flip_rate"])*1000,v["flips_accepted"])
        k = sum(p>0 for p in h["per_recording_flip_rate"])
        assert k == h["recordings_with_a_flip"]
        close(beta_dist.ppf(.025,k,21-k),h["share_ci95_clopper_pearson"][0])
        close(beta_dist.ppf(.975,k+1,20-k),h["share_ci95_clopper_pearson"][1])
    for cmp in ("G1+","G2S","B3"):
        close(held["gates"]["G3"]["beta=2"]["utility"]-held["gates"][cmp]["beta=2"]["utility"],
              held["contrasts_beta2"]["G3-"+cmp]["mean"])
    lc = read("phase6/learning_curve_chambers.json")["learning_curve_chambers"]
    close(lc["levels"]["0"]["G3-G1+"]["mean"]-lc["levels"]["all"]["G3-G1+"]["mean"],lc["H2"]["mean"])
    assert not lc["H2"]["supported"]
    liu = read("phase6/h5_liuice.json")
    for s in liu["studies"].values():
        close(s["utility"]["G3"]-s["utility"]["G2S"],s["shifted_G3_minus_C"])
        assert s["pass"] == (s["delta_hat"] <= liu["delta"])
    seed = read("tep/seed_audit.json")
    for split in ("training","testing"):
        assert seed[split]["units"] == 10500 and seed[split]["distinct_prefixes"] == 500
        assert seed[split]["group_sizes"] == {"21":500} and seed[split]["every_group_is_one_simulationRun"]
    risk = read("tep/seed_ltt.json")
    assert risk["calibration_seeds"] == risk["test_seeds"] == 100 and risk["delta"] == .10
    # Recompute the implemented conservative HB tail; no new observations.
    gate = risk["gates"]["G1+"]
    for alpha, target in [(0.10,.30),(.05,.15),(.02,0)]:
        r = gate[f"alpha={alpha:g}"]
        p = []
        for loss in gate["calibration_mean_seed_harm"]:
            a = min(loss,alpha)
            h = (a*math.log(a/alpha)+(1-a)*math.log((1-a)/(1-alpha))) if a else -math.log(1-alpha)
            p.append(min(math.exp(-100*h),math.e*binom.cdf(math.ceil(100*loss),100,alpha)))
        np.testing.assert_allclose(p,r["p_values"],atol=1e-12,rtol=1e-10)
        first = next((i for i,v in enumerate(p) if v > .10),len(p))
        close(first/20,target)
        close(r["share_accepted"],target)
        assert r["certified"] == bool(target)
        if target:
            close(r["test_mean_seed_harm"],(72 if alpha==.10 else 38)/1800)
    print("PASS: aggregate split, support, utility, flip, interval and G1+ calibration checks.")
    print("Not a new training replication, raw-data leakage review, or proof of seed independence.")
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"axes.titleweight":"bold","figure.dpi":150})
    navy, teal, grey = "#283E59", "#087E8B", "#64748B"
    keys=["G3-G1+","G3-G2S","G3-B3","G3-G3piI","G3-G3piD"]
    labels=["G3 − G1+ (primary)","G3 − G2S","G3 − B3","G3 − structural placebo","G3 − statistical placebo"]
    fig,ax=plt.subplots(figsize=(6.8,3.25),layout="constrained")
    for i,key in enumerate(keys):
        c=held["contrasts_beta2"][key]; m=1000*c["mean"]; lo,hi=[1000*x for x in c["ci95"]]
        ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt="o",color=navy if i==0 else teal,capsize=3)
    ax.axvline(0,color=grey,ls="--",lw=1)
    ax.set(yticks=range(len(keys)),yticklabels=labels,xlabel="Utility difference × 1,000 (95% recording-bootstrap interval)")
    ax.invert_yaxis(); ax.grid(axis="x",alpha=.18)
    fig.savefig(OUT/"paper1_contrasts.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    fig,(a,b)=plt.subplots(1,2,figsize=(6.8,3.2),layout="constrained")
    names=["B1","B3","G1+","G3"]; yy=np.arange(len(names))
    k=np.array([harm["B1 (always fuse)" if n=="B1" else n]["recordings_with_a_flip"] for n in names])
    vv=np.array([held["gates"][n]["beta=2"]["utility"] for n in names])
    col=[grey,teal,navy,navy]
    a.barh(yy,k,color=col);a.set(xlim=(0,20),xticks=[0,5,10,15,20],yticks=yy,yticklabels=names,xlabel="Recordings with ≥1 flip (of 20)",title="(a) Harm")
    for i,j in enumerate(k):a.text(j+.25,i,str(j),va="center")
    b.barh(yy,vv,color=col);b.set(xlim=(0,.21),yticks=yy,yticklabels=[],xlabel="Mean utility (β = 2)",title="(b) Utility")
    for i,j in enumerate(vv):b.text(j+.002,i,f"{j:.5f}",va="center",fontsize=8)
    for ax in (a,b):ax.invert_yaxis();ax.grid(axis="x",alpha=.15)
    fig.savefig(OUT/"paper1_harm_utility.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.45),layout="constrained")
    ax.plot(np.array(gate["thresholds_share_accepted"])*100,np.array(gate["calibration_mean_seed_harm"])*100,color=grey,marker=".",label="Calibration mean (100 seeds)")
    for alpha,c in [(0.10,navy),(.05,teal),(.02,"#B45309")]:
        r=gate[f"alpha={alpha:g}"];ax.axhline(alpha*100,color=c,ls="--",lw=1,alpha=.8,label=f"Target {alpha:.0%}")
        if r["certified"]:
            m=r["test_mean_seed_harm"]*100;lo,hi=np.array(r["test_seed_ci95"])*100
            ax.errorbar(r["share_accepted"]*100,m,yerr=[[m-lo],[hi-m]],fmt="s",color=c,capsize=3)
    ax.annotate("2%: no certified threshold",(67,2),xytext=(53,3.5),fontsize=8,color="#B45309")
    ax.set(xlim=(0,102),ylim=(0,25),xlabel="Nominal development disagreement share eligible (%)",ylabel="Mean run harm per seed (%)")
    ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=8)
    fig.savefig(OUT/"paper1_seed_calibration.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    print("Exported 3 vector PDFs from frozen metrics.")
if __name__=="__main__":
    main()
