
from pathlib import Path
import json, tarfile, re, hashlib, textwrap
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/"data"; FIG=ROOT/"figures"; FIG.mkdir(exist_ok=True)
H=json.loads((DATA/"primary_source_extract.json").read_text())
files={"V1":"micore_fast_metrics_derived.tar.gz","V2":"micore_dense_v2_metrics.tar.gz","V3.1":"micore_v3_1_metrics.tar.gz","V4":"micore_v4_metrics.tar.gz","V5":"micore_v5_metrics.tar.gz","V6":"micore_v6_confirm_metrics.tar.gz"}
R={}
for v,fn in files.items():
    with tarfile.open(DATA/fn) as t:
        R[v]={Path(n).parent.name:json.load(t.extractfile(n)) for n in t.getnames() if n.endswith("/metrics.json")}
J=pd.read_csv(DATA/"protected_jobs.csv")
G=pd.read_csv(DATA/"protected_groups.csv").merge(J.drop(columns=["final_accuracy","trajectory_accuracy","early_accuracy","final_cost"]),on="task",validate="many_to_one")
assert len(J)==360 and len(G)==18000 and J.task.nunique()==360 and G.groupby("task").group.nunique().eq(50).all()
assert set(G.group)==set(range(451,501))
for row in J.itertuples():
    m=R["V6"][row.task]
    assert abs(m["final_accuracy"]-row.final_accuracy)<1e-12
    assert abs(m["mean_accuracy"]-row.trajectory_accuracy)<1e-12
    assert abs(m["final_cost"]-row.final_cost)<1e-12
assert np.allclose(G.groupby("task").final.mean().sort_index(),J.set_index("task").final_accuracy.sort_index())
C=["#375A7F","#178A80","#CF8235","#785A9B","#9C505B","#6B7785"]
M={"clean":C[0],"drift":C[1],"route":C[2]}
conditions=["clean","noise03","drop30","outage30","drift"]
clabels=["Clean","Noise","Dropout","Outage","Drift"]
models=["clean","drift","route"]
labels={"clean":"Clean model","drift":"Drift-trained","route":"Routed"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#26384A","xtick.color":"#26384A","ytick.color":"#26384A","axes.titlesize":12,"axes.titleweight":"bold","axes.grid":False,"figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42})
pages=[]; exports=[]
pdf=PdfPages(ROOT.parent/"MICoRe_FUSE_Visual_Atlas.pdf")
def new(title,subtitle,kind="single",size=(11.5,7.3)):
    f=plt.figure(figsize=size)
    f.text(.065,.965,title,fontsize=17,fontweight="bold",color="#1A344B",va="top")
    f.text(.065,.915,subtitle,fontsize=10,color="#536679",va="top")
    if kind=="single": ax=f.add_axes([.12,.22,.79,.62])
    elif kind=="two": ax=[f.add_axes([.1,.24,.37,.57]),f.add_axes([.57,.24,.36,.57])]
    elif kind=="three": ax=[f.add_axes([.075+i*.315,.24,.26,.57]) for i in range(3)]
    return f,ax
def save(f,name,section,source,caption,rank="Supplement"):
    idx=len(pages)+1; slug=f"{idx:02d}_{name}"
    f.text(.065,.125,"\n".join(textwrap.wrap(caption,125)),va="top",fontsize=9.2,color="#26384A")
    f.text(.065,.047,"\n".join(textwrap.wrap("Source: "+source,145)),va="bottom",fontsize=7.5,color="#64748B")
    f.text(.94,.047,f"{idx:02d}",ha="right",fontsize=10,color="#64748B")
    f.savefig(FIG/(slug+".pdf")); f.savefig(FIG/(slug+".png"),dpi=210)
    pdf.savefig(f); plt.close(f)
    pages.append({"figure":idx,"name":slug,"study":section,"recommended_use":rank,"source":source,"caption":caption})
def grid(ax,axis="y"): ax.grid(axis=axis,alpha=.18); ax.set_axisbelow(True)
def heat(ax,z,rows,cols,fig,div=False,fmt=".1f",label=""):
    z=np.asarray(z,float)
    if div:
        lim=max(abs(np.nanmin(z)),abs(np.nanmax(z)),.001)
        im=ax.imshow(z,aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    else: im=ax.imshow(z,aspect="auto",cmap="YlGnBu")
    ax.set_xticks(range(len(cols)),cols);ax.set_yticks(range(len(rows)),rows)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i,j]):
                rgba=im.cmap(im.norm(z[i,j])); lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(j,i,format(z[i,j],fmt),ha="center",va="center",fontsize=9,color="black" if lum>.48 else "white")
    fig.colorbar(im,ax=ax,pad=.025,shrink=.85,label=label)
    return im
def df_run(v):
    return pd.DataFrame([{"task":k,**{a:b for a,b in m.items() if isinstance(b,(int,float,str,bool)) or b is None},"final":m.get("final_accuracy",m.get("accuracy",m.get("accuracy_by_step",[np.nan])[-1]))} for k,m in R[v].items()])
D={v:df_run(v) for v in R}
def match(v,pat):
    result=[]
    for n,m in R[v].items():
        hit=re.fullmatch(pat,n)
        if hit:
            result.append({**hit.groupdict(),"task":n,"final":m.get("final_accuracy",m.get("accuracy",m.get("accuracy_by_step",[np.nan])[-1])),"trajectory":m.get("mean_accuracy",np.mean(m.get("accuracy_by_step",[np.nan]))),"cost":m.get("final_cost",m.get("mean_cost_by_step",[np.nan])[-1])})
    return pd.DataFrame(result)
def series_for(ax,rows,x,y,group,order=None,scale=1):
    for i,(k,g) in enumerate(rows.groupby(group,sort=False)):
        g=g.sort_values(x);ax.plot(g[x],scale*g[y],marker="o",label=k,color=C[i%len(C)])
    ax.legend(frameon=False);grid(ax)
def foot(v): return files[v]
# 01 historical pairs, explicit separate endpoints
f,axes=new("Early evidence: gains did not consistently survive controls","Historical pilots | AP/AUPRC, different tasks and populations; no cross-stage pooling","three")
hist=[("Early binary detection",["Joint","Independent"],[.9290,.9283]),("V3 localization",["Learned","Logistic"],[.6240,.6188]),("V4B physical pilot",["Full covariance","Early-fusion LR"],[.465933,.653190])]
for ax,(title,n,val) in zip(axes,hist):
    ax.bar([0,1],val,color=[C[0],C[1]],width=.55);ax.set_xticks([0,1],n,rotation=18,ha="right");ax.set_ylim(0,1.07);ax.set_title(title);grid(ax)
    for i,x in enumerate(val):ax.text(i,x+.025,f"{x:.4f}",ha="center",fontsize=10)
axes[0].set_ylabel("Reported AP / AUPRC")
save(f,"historical_controls","History","V8.2 proposal historical ledger; V4B saved-prediction check","Early and original V3 results have incomplete provenance; V4B metrics were recomputed but used a within-recording split. These are context, not independent confirmation.")
# 02 correction-harm map
f,ax=new("Chambers: corrections versus negative flips","Study A | Held-out pairs, 20 test recordings; utility penalty beta = 2")
gates=H["gates"]
for k,(u,r,c,h) in gates.items():
    ax.scatter(h,c,s=80 if k in ["G3","B3","B1","Oracle"] else 30,color=C[1] if k=="G3" else C[0],alpha=.85)
    if k in ["G3","B3","B1","B0","Oracle","G2"]:
        offs={"G3":(8,-17),"G2":(8,9),"B3":(-25,12),"B1":(8,4),"Oracle":(8,4),"B0":(8,4)}[k]
        ax.annotate(k,(h,c),xytext=offs,textcoords="offset points",fontsize=10)
ax.set(xlabel="Incorrect overrides (negative flips)",ylabel="Corrective overrides");grid(ax);ax.set_xlim(-30,640);ax.set_ylim(-150,5200)
save(f,"correction_harm_map","Study A","results/phase6/test_chambers_heldout.json, beta=2","G3 and the learned comparators are tightly clustered; the plug-in B3 has fewer negative flips at a similar correction count. Oracle is label-aware and not deployable.","Main paper")
# 03 learning curves
f,ax=new("Does physics help when shared-pair support is scarce?","Study A | Frozen learning-curve experiment; 95% recording-bootstrap intervals")
for i,(k,arr) in enumerate(H["scarcity"].items()):
    ar=np.array(arr);x=np.arange(4)+(i-.5)*.08
    ax.errorbar(x,1000*ar[:,0],yerr=1000*np.vstack([ar[:,0]-ar[:,1],ar[:,2]-ar[:,0]]),fmt="o-",capsize=4,label=k,color=C[i])
ax.axhline(0,color="#444",lw=1);ax.set_xticks(range(4),["0","1","2","All"]);ax.set(xlabel="Training pairs sharing a class with held-out pair",ylabel="Utility contrast (× 1,000)");grid(ax);ax.legend(frameon=False)
save(f,"scarcity_intervals","Study A","results/phase6/learning_curve_chambers.json","The uncertainty intervals include zero at every level; the scarcity hypothesis remains unsupported. Do not infer equivalence from non-significance.","Main paper")
# 04 heatmap per recording
f,ax=new("Where harmful diagnostic changes concentrate","Study A | Observed flip rate per test recording; 20 measured recordings")
z=100*np.array(list(H["harm"].values()))
im=ax.imshow(z,aspect="auto",cmap="YlOrRd",vmin=0,vmax=25);ax.set_yticks(range(4),list(H["harm"]));ax.set_xticks(range(20),range(1,21));ax.set_xlabel("Recording index (archive order)")
for i in range(4):
    for j in range(20):
        if z[i,j]>0:ax.text(j,i,f"{z[i,j]:.1f}",ha="center",va="center",fontsize=8,color="white" if z[i,j]>13 else "#242424")
f.colorbar(im,ax=ax,label="Negative flips (%)")
save(f,"recording_harm_heatmap","Study A","results/phase6/harm_chambers.json","Gating reduces the number of affected recordings from 11/20 to 4/20, but a small set of recordings still experiences substantial harm.","Main paper")
# 05 shift paired
f,ax=new("A small relative gap can hide absolute failure under shift","Study A | LiU-ICE magnitude holdout versus WLTP to FTP-75")
for i,(k,vals) in enumerate(H["shift"].items()):
    ax.plot([1000*x for x in vals],[i,i],color="#9AA9B5",lw=3)
    for j,x in enumerate(vals):ax.scatter(x*1000,i,color=C[j],s=85,label=["G2S","G3"][j] if i==0 else None,zorder=3)
ax.axvline(0,color="#333",ls="--");ax.set_yticks([0,1],["Magnitude","Cycle shift"]);ax.set_ylim(-.5,1.5);ax.set_xlabel("Absolute utility (× 1,000)");ax.legend(frameon=False);grid(ax,"x")
save(f,"shift_absolute_utility","Study A","results/phase6/h5_liuice.json","The relative robustness criterion passes, while both gates have negative absolute utility on the driving-cycle shift.","Main paper")
# 06 TEP calibration curve
f,ax=new("Run-harm calibration: acceptance is not risk-free","Study B | 1,800 calibration and 1,800 separate test runs; G1+ and G2 identical")
x=np.arange(1,21)*5;y=np.array(H["tep_calibration_counts"])/18
ax.step(x,y,where="post",color=C[0],label="Calibration observed harm")
for j,(q,count,lo,hi,alpha) in enumerate(H["tep_test"]):
    r=count/18;ax.errorbar(q*100,r,yerr=[[r-lo*100],[hi*100-r]],fmt="o",capsize=4,color=C[1],label="Test observed harm (95% exact CI)" if j==0 else None)
    ax.plot([q*100-3,q*100+3],[alpha*100]*2,ls="--",color=C[2],label="Certified risk target" if j==0 else None)
ax.set(xlabel="Nominal acceptance fraction (%)",ylabel="Runs with at least one negative flip (%)");grid(ax);ax.legend(frameon=False,loc="upper left")
save(f,"tep_risk_acceptance_curve","Study B","results/tep/test.json, ltt.gates.G2","The 2% certified target has observed test harm 2.11%; the finite-sample calibration statement is not a deterministic bound on the observed test fraction.","Main paper")
# 07 TEP outcome lollipop
f,ax=new("TEP: trading corrective updates for fewer wrong flips","Study B | Development-selected override operating point")
for i,(k,(u,c,h,n)) in enumerate(H["tep_gates"].items()):
    ax.plot([h,c],[i,i],color="#B3BEC7",lw=2);ax.scatter(c,i,color=C[1],s=75,label="Corrections" if i==0 else None);ax.scatter(h,i,color=C[4],s=75,label="Negative flips" if i==0 else None)
    ax.text(max(h,c)+20,i,f"U={u:+.6f}",va="center",fontsize=9)
ax.set_yticks(range(4),list(H["tep_gates"]));ax.set_xlim(-50,1400);ax.invert_yaxis();ax.set_xlabel("Accepted disagreement outcomes");ax.legend(frameon=False);grid(ax,"x")
save(f,"tep_correction_flip_dumbbell","Study B","results/tep/test.json, test.gates","G1+ and G2 have identical acceptances and utility. Oracle is a retrospective, label-aware comparison, not a feasible method.")
# 08 campaign composition
f,ax=new("Six AMD campaigns: computational coverage","Study C | Completed jobs and available metric reports; separate quantities")
totals=[151,100,1352,807,1818,1873]
rep=[len(R[v]) for v in files]
x=np.arange(6);ax.bar(x,rep,color=C[0],label="Metrics reports");ax.bar(x,np.array(totals)-rep,bottom=rep,color="#C5CFDA",label="Other completed jobs")
for i,t in enumerate(totals):ax.text(i,t+30,f"{t:,}",ha="center")
ax.set_xticks(x,list(files));ax.set(ylabel="Jobs / reports",ylim=(0,2100));ax.legend(frameon=False);grid(ax)
save(f,"campaign_inventory","Study C","Archived summary.json and metrics.json inventory","V6 includes 360 protected evaluations. Counts include training, gate evaluations and other work, not statistically independent trials; V1 derived archive has fewer metric reports than total completed jobs.")
# 09 V1 policy lines
d=match("V1",r"tep_(?P<arch>gru|tcn|mlp)_(?P<seed>\d+)_(?P<policy>fixed|entropy|random|decision)_b(?P<budget>\d+)")
d["budget"]=d.budget.astype(int)
f,axes=new("Early policy sweep: little separation at higher budgets","Study C | V1 exploratory TEP, shown separately by backbone","three")
for ax,arch in zip(axes,["gru","tcn","mlp"]):
    sub=d[d.arch==arch]; agg=sub.groupby(["policy","budget"]).final.mean().reset_index()
    for i,(pol,g) in enumerate(agg.groupby("policy")):
        ax.plot(g.budget,100*g.final,"o-",label=pol,color=C[i])
    ax.set_title(arch.upper());ax.set_xlabel("Paid budget");grid(ax);ax.set_ylim(75,90)
axes[0].set_ylabel("Final accuracy (%)");axes[-1].legend(frameon=False,fontsize=8)
save(f,"v1_policy_sweep","Study C / V1",foot("V1"),"Means use available seed-policy records. Initial sweep used different training and observation protocols from later campaigns; it is not a version-to-version leaderboard.")
# 10 V2 seed slope
d=match("V2",r"(?P<arch>tcn|gru)_(?P<seed>\d+)_(?P<policy>fixed|entropy|random|decision)_b(?P<budget>\d+)")
f,axes=new("Dense V2: matched seeds expose small acquisition gains","Study C | Fixed zero-budget vs entropy and decision at five paid acquisitions","two")
for ax,arch in zip(axes,["tcn","gru"]):
    z=d[(d.arch==arch)&(((d.policy=="fixed")&(d.budget=="0"))|((d.policy.isin(["entropy","decision"]))&(d.budget=="5")))].copy();z["key"]=z.policy+"-"+z.budget
    pv=z.pivot(index="seed",columns="key",values="final")[["fixed-0","entropy-5","decision-5"]]*100
    for _,r in pv.iterrows():ax.plot(range(3),r.values,marker="o",alpha=.55,lw=1,color=C[0])
    ax.plot(range(3),pv.mean(),marker="D",color=C[2],lw=3,label="Mean")
    ax.set_xticks(range(3),["Fixed 0","Entropy 5","Decision 5"]);ax.set_title(arch.upper());grid(ax);ax.legend(frameon=False)
axes[0].set_ylabel("Final accuracy (%)")
save(f,"v2_seed_slopes","Study C / V2",foot("V2"),"Each thin line is a matched training seed; large markers give the mean. Acquisition-policy gains are small in the dense-model setting.")
# 11 V3 heatmap policy effect
d=match("V3.1",r"f(?P<free>\d+)_(?P<arch>tcn|gru|transformer)_(?P<seed>\d+)_dev_(?P<policy>fixed|entropy|random|decision)_b(?P<budget>\d+)_(?P<schedule>uniform|early)_h0_clean")
d["free"]=d.free.astype(int)
sub=d[(d.schedule=="uniform")&(d.budget=="5")]
f,ax=new("Sensor scarcity determines the value of active acquisition","Study C | V3.1, uniform schedule, five paid acquisitions, matched fixed policy")
z=sub.groupby(["free","policy"]).final.mean().unstack()
z=(z[["random","entropy","decision"]].sub(z.fixed,axis=0))*100
heat(ax,z,z.index,["Random","Entropy","Decision"],f,True,label="Gain vs fixed (pp)");ax.set_ylabel("Always-available sensors")
save(f,"v3_scarcity_policy_heatmap","Study C / V3.1",foot("V3.1"),"Policy effects are largest when few sensors are continuously available and shrink as free coverage increases.","Main paper")
# 12 V3 cost trajectories
f,axes=new("When the budget is spent matters","Study C | V3.1, eight free sensors, entropy B=5, TCN, three seeds","two")
for i,sch in enumerate(["early","uniform","trigger"]):
    sel=[m for n,m in R["V3.1"].items() if re.fullmatch(rf"f8_tcn_\d+_dev_entropy_b5_{sch}_h0_clean",n)]
    if not sel:continue
    for ax,key in zip(axes,["accuracy_by_step","mean_cost_by_step"]):
        y=np.mean([m[key] for m in sel],axis=0);ax.plot(np.arange(len(y)),y*(100 if key=="accuracy_by_step" else 1),label=sch,color=C[i])
for ax,y in zip(axes,["Accuracy (%)","Cumulative acquisition cost"]):ax.set(xlabel="Replay checkpoint",ylabel=y);grid(ax);ax.legend(frameon=False)
save(f,"v3_schedule_trajectories","Study C / V3.1",foot("V3.1"),"Early, uniform and trigger scheduling trade the timing of acquired evidence against the evolving diagnosis. Cost is attempted acquisitions, not a financial estimate.")
# 13 V4 recurrence
d=D["V4"];sub=d[(d.split=="dev")&(d.robust==1)&(d.subset==0)&(d.policy=="lookahead")&(d.budget==5)&(d.schedule=="uniform")&(d.stress=="clean")]
print("V4 subset",sub[["variant","free"]].value_counts().to_dict())
f,ax=new("Temporal state versus local reset across sensor coverage","Study C | V4 robust compact-summary models, lookahead B=5")
pv=sub.groupby(["free","variant"]).final.mean().unstack()*100
for i,row in pv.iterrows():
    ax.plot([row["local"],row["memory"]],[i,i],color="#B3BEC7",lw=2)
    ax.scatter(row["local"],i,color=C[0],s=70,label="Local" if i==pv.index[0] else None);ax.scatter(row["memory"],i,color=C[1],s=70,label="Memory" if i==pv.index[0] else None)
ax.set_yticks(pv.index);ax.set(xlabel="Final accuracy (%)",ylabel="Free sensors");grid(ax,"x");ax.legend(frameon=False)
save(f,"v4_recurrence_dumbbell","Study C / V4",foot("V4"),"Compact summaries with temporal recurrence generally outperform matched local/reset models in these development evaluations.")
# 14 V5 raw window memory
d=D["V5"];sub=d[(d.split=="dev")&(d.subset==0)&(d.policy=="entropy")&(d.budget==5)&(d.schedule=="uniform")&(d.stress=="clean")&(d.variant.isin(["base","memory","robust"]))]
f,axes=new("Raw-window memory: gains depend on free sensors and backbone","Study C | V5, clean development, entropy B=5, mean over three seeds","two")
for ax,k in zip(axes,["tcn","transformer"]):
    for i,(v,g) in enumerate(sub[sub.kind==k].groupby("variant")):
        agg=g.groupby("free").final.agg(["mean","min","max"])
        xx=agg.index.to_numpy(float);yy=agg["mean"].to_numpy(float)*100
        ax.plot(xx,yy,marker="o",label=v,color=C[i]);ax.fill_between(xx,agg["min"].to_numpy(float)*100,agg["max"].to_numpy(float)*100,alpha=.1,color=C[i])
    ax.set_title(k.upper());ax.set(xlabel="Free sensors",ylim=(65,100));grid(ax);ax.legend(frameon=False)
axes[0].set_ylabel("Final accuracy (%)")
save(f,"v5_memory_sensor_curves","Study C / V5",foot("V5"),"Bands show the observed minimum and maximum of three training seeds, not statistical confidence intervals. Missing configurations are not interpolated beyond the observed sensor range.","Main paper")
# 15 matched planner
sub=d[(d.variant=="robust")&(d.split=="dev")&(d.schedule=="pair")&(d.stress=="clean")&(d.policy.isin(["entropy","twoquery"]))&(d.budget.isin([4,10]))]
pv=sub.pivot(index=["free","kind","seed","subset","budget"],columns="policy",values="final").dropna()
f,ax=new("Two-query planning versus entropy: a paired null-like contrast","Study C | V5 matched development replays, same acquisition budget")
delta=(pv.twoquery-pv.entropy)*100
for i,(free,g) in enumerate(delta.groupby(level="free")):
    for j,(b,v) in enumerate(g.groupby(level="budget")):
        y=np.arange(len(v));xx=np.full(len(v),i+(j-.5)*.23)+np.linspace(-.07,.07,len(v));ax.scatter(xx,v,s=24,alpha=.65,color=C[j],label=f"Budget {b}" if i==0 else None)
        ax.scatter(i+(j-.5)*.23,v.mean(),marker="D",s=90,color=C[j],edgecolor="black",zorder=5)
ax.axhline(0,color="#333",ls="--");ax.set_xticks(range(len(delta.groupby(level="free"))),list(delta.groupby(level="free").groups));ax.set(xlabel="Free sensors",ylabel="Two-query minus entropy (pp)");grid(ax);ax.legend(frameon=False)
save(f,"v5_planner_paired_points","Study C / V5",foot("V5"),f"{len(delta)} matched records; diamonds indicate group means. Win/tie/loss: {(delta>1e-8).sum()}/{(abs(delta)<=1e-8).sum()}/{(delta<-1e-8).sum()}. No independent-run significance claim.","Main paper")
# 16 V5 long-horizon
f,axes=new("Long-horizon policy replay","Study C | V5 robust models, paired schedule, budget four","two")
for ax,free in zip(axes,[8,16]):
    for i,pol in enumerate(["entropy","twoquery"]):
        sel=[m for m in R["V5"].values() if m.get("variant")=="robust" and m.get("split")=="long" and m.get("free")==free and m.get("budget")==4 and m.get("policy")==pol and m.get("stress")=="clean"]
        yy=np.mean([m["accuracy_by_step"] for m in sel],axis=0)*100
        ax.plot(np.arange(len(yy)),yy,label=pol,color=C[i],lw=1.7,ls=["-","--"][i])
    ax.set(title=f"{free} free sensors",xlabel="Replay checkpoint",ylabel="Accuracy (%)");grid(ax);ax.legend(frameon=False)
save(f,"v5_long_horizon_replay","Study C / V5",foot("V5"),"Long-horizon replays reuse development groups; close traces are evidence against a large planning advantage in this setting, not proof of equivalence.")
# 17 V6 cache contrasts
d=D["V6"];sub=d[(d.split=="dev")&(d.subset==0)&(d.budget==5)&(d.policy=="entropy")&(d.stress=="clean")&(d.variant.isin(["cachecontrol","nocache","norec"]))]
pv=sub.pivot(index=["free","kind","seed"],columns="variant",values="final").dropna()
f,ax=new("What is responsible for the memory gain?","Study C | V6 matched clean development ablations, 12 configurations")
y=np.arange(len(pv));ax.axvline(0,color="#333",ls="--")
for i,k in enumerate(["nocache","norec"]):
    x=100*(pv[k]-pv.cachecontrol);ax.scatter(x,y+(i-.5)*.23,color=C[i],s=46,label=["Remove explicit cache","Remove recurrence"][i])
ax.set_yticks(y,[f"{int(f)} / {'TF' if k=='transformer' else k.upper()} / s{int(s)}" for f,k,s in pv.index]);ax.set_xlabel("Accuracy difference vs cache control (pp)");ax.invert_yaxis();grid(ax,"x");ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.06),ncol=2)
save(f,"v6_cache_recurrence_paired","Study C / V6",foot("V6"),"Matched results distinguish ordinary temporal recurrence from explicit paid-evidence caching. The no-cache effect is near zero, whereas no-recurrence is consistently harmful.","Main paper")
# 18 matched robustness deltas
sub=d[(d.split=="dev")&(d.subset==0)&(d.budget==5)&(d.policy=="entropy")&(d.variant.isin(["robustcontrol","drift","route"]))]
pv=sub.groupby(["stress","variant"]).final.mean().unstack().reindex(conditions)
f,ax=new("Drift-aware training redistributes robustness","Study C | V6 matched, equally trained robust control; development only")
z=100*pv[["drift","route"]].sub(pv.robustcontrol,axis=0)
heat(ax,z,clabels,["Drift-trained","Routed"],f,True,label="Gain vs robust control (pp)")
save(f,"v6_matched_corruption_delta","Study C / V6",foot("V6"),"Drift augmentation gives a large gain under drift but can reduce performance under other corruptions. The protected protocol did not include the equally trained robust control.","Main paper")
# 19 routing threshold tuning
F=json.loads((DATA/"FROZEN_PROTOCOL.json").read_text())
f,ax=new("Gate selection favors low observable-quality thresholds","Study C | V6 frozen selection, gate partition only")
xx=np.arange(6); chosen=[]
for e in F["entries"]:
    ys=np.array([e["gate_scores"][str(i)] for i in xx])*100
    color=C[0] if e["f"]==8 else C[1]
    ax.plot(xx,ys,color=color,alpha=.45,marker=".",lw=1.3)
    j=int(np.argmax(ys));ax.scatter(j,ys[j],s=33,color=color,edgecolor="#222",linewidth=.5);chosen.append(j)
ax.set_xticks(xx,["0.05","0.15","0.30","0.50","0.80","1.20"]);ax.set(xlabel="Candidate threshold (V6 source grid)",ylabel="Gate objective (%)")
ax.legend(handles=[Line2D([0],[0],color=C[0],label="8 free"),Line2D([0],[0],color=C[1],label="16 free")],frameon=False);grid(ax)
# index labels replaced below from source grid if necessary
save(f,"v6_gate_threshold_sweep","Study C / V6","FROZEN_PROTOCOL.json, entries.gate_scores","Each curve is one of 12 model configurations; filled markers identify maximal recorded gate scores. Protected outcomes were not used for selection.")
# 20 training losses
with tarfile.open(DATA/files["V6"]) as t:
    epochs={Path(n).parent.name:json.load(t.extractfile(n)) for n in t.getnames() if n.endswith("/epochs.json")}
    joint={Path(n).stem:json.load(t.extractfile(n)) for n in t.getnames() if "/joint_detection_revision/" in n and n.endswith(".json") and Path(n).name!="COMPLETE.json"}
f,axes=new("Training diagnostics: warm-started full-information references","Study C | V6 recorded training objective, no validation-loss claim","two")
for ax,k in zip(axes,["tcn","transformer"]):
    for i,(n,ep) in enumerate(sorted(epochs.items())):
        if re.fullmatch(rf"full52_{k}_s\d+_train",n):
            ax.plot([e["epoch"] for e in ep],[e["loss"] for e in ep],label=re.search(r"s(\d+)",n).group(1),lw=1.7)
    ax.set(title=k.upper(),xlabel="Epoch",ylabel="Recorded training loss");grid(ax);ax.legend(title="Seed",frameon=False)
save(f,"v6_full_reference_training","Study C / V6",foot("V6")+", epochs.json","Training losses are diagnostic evidence only. Falling training loss does not establish external generalization or an upper bound.")
# 21 physical b2 accuracy F1 map
sub=d[(d.dataset.notna())&(d.policy=="sensitivity")&(d.budget==2)&(d.condition=="clean")&(d.variant.isin(["local","memory","balanced"]))]
f,ax=new("Accuracy can conceal minority-class failure","Study C | Six physical tasks, V6 sensitivity acquisition B=2")
for i,(k,g) in enumerate(sub.groupby("dataset")):
    for j,v in enumerate(["local","memory","balanced"]):
        q=g[g.variant==v];ax.scatter(100*q.accuracy,100*q.macro_f1,marker=["o","s","^"][j],color=C[i],s=37,alpha=.8)
        if len(q):
            ax.scatter(100*q.accuracy.mean(),100*q.macro_f1.mean(),marker=["o","s","^"][j],color=C[i],s=96,edgecolor="#222",linewidth=.7,label=k.replace("hydraulic_","").replace("liuice","LiU-ICE") if j==0 else None)
ax.plot([0,100],[0,100],color="#777",ls="--",lw=1);ax.set(xlabel="Accuracy (%)",ylabel="Macro F1 (%)",xlim=(15,102),ylim=(10,102));grid(ax)
leg=ax.legend(frameon=False,loc="upper left",fontsize=8);ax.add_artist(leg)
ax.legend(handles=[Line2D([0],[0],marker=m,color="#666",ls="",label=v) for m,v in zip(["o","s","^"],["Local","Memory","Balanced"])],loc="lower right",frameon=False,fontsize=8)
save(f,"physical_accuracy_f1_gap","Study C / V6",foot("V6"),"Small symbols are individual seeds and large symbols their means. Hydraulic valve memory results need leakage verification; accuracy alone is inadequate for imbalanced classes.","Main paper")
# 22 graph comparison
f,ax=new("Does the measured graph improve prediction?","Study C | V6 Chambers graph and shuffled-graph controls, sensitivity B=2")
ss=d[(d.dataset=="chambers")&(d.policy=="sensitivity")&(d.budget==2)&(d.condition=="clean")]
for i,(v,g) in enumerate(ss.groupby("variant")):
    ax.scatter(g.forecast_batch_mean_mse,g.macro_f1*100,color=C[i%len(C)],s=50,label=v)
ax.set(xlabel="Recorded next-window forecasting MSE (lower is better)",ylabel="Macro F1 (%)");grid(ax);ax.legend(frameon=False)
save(f,"physical_graph_forecast_scatter","Study C / V6",foot("V6"),"Forecasting error and classification quality are separate endpoints. The physical graph is not established as universally superior to shuffled or simpler controls.")
# 23 physical corruption heatmap
ss=d[(d.dataset.notna())&(d.policy=="fixed")&(d.budget==0)&(d.variant.isin(["local","memory","balanced"]))]
z=ss.groupby(["dataset","variant","condition"]).macro_f1.mean().unstack("variant")
# matched memory effect vs local
z=(z.memory-z.local).unstack("condition")*100
z=z.reindex(columns=["clean","noise03","drop30","drift"])
f,ax=new("Physical sequence memory has task-specific effects","Study C | V6 zero-budget measured-window evaluations")
heat(ax,z,[x.replace("hydraulic_","").replace("liuice","LiU-ICE") for x in z.index],["Clean","Noise","Dropout","Drift"],f,True,label="Memory minus local macro F1 (pp)")
save(f,"physical_corruption_memory_delta","Study C / V6",foot("V6"),"The zero-budget matched comparison shows mixed effects across tasks and conditions. Corruption is imposed in replay; the underlying recordings are measured.")
# 24 joint tradeoff
f,axes=new("Alarm suppression trades away diagnostic performance","Study C | V6 joint detection/revision, gate-selected parameters","two")
for i,(n,m) in enumerate(sorted(joint.items())):
    b=m["dev_unrestricted"];q=m["dev"]
    axes[0].plot([b["false_alarm"]*100,q["false_alarm"]*100],[b["final"]*100,q["final"]*100],color="#95A5B3",alpha=.55)
    axes[0].scatter(b["false_alarm"]*100,b["final"]*100,color=C[0],s=27);axes[0].scatter(q["false_alarm"]*100,q["final"]*100,color=C[2],s=27)
    axes[1].plot([0,1],[b["harmful"],q["harmful"]],color=C[4] if q["harmful"]>b["harmful"] else C[1],alpha=.65,marker="o")
axes[0].set(xlabel="Nominal false-alarm rate (%)",ylabel="Final accuracy (%)")
axes[1].set_xticks([0,1],["Unrestricted","Joint"]);axes[1].set_ylabel("Harmful revision count")
for ax in axes:grid(ax)
axes[0].legend(handles=[Line2D([0],[0],marker="o",ls="",color=C[0],label="Unrestricted"),Line2D([0],[0],marker="o",ls="",color=C[2],label="Joint")],frameon=False)
save(f,"joint_alarm_revision_tradeoff","Study C / V6",foot("V6")+", joint_detection_revision/*.json","Each line connects the same configuration. Alarm reductions do not imply fewer harmful revisions; this is not a formal safety certificate.","Main paper")
# 25 protected trajectories
f,axes=new("Protected diagnosis over time, not just at the last checkpoint","Study C | Reserved groups 451-500, acquisition budget five","two")
for ax,cond in zip(axes,["clean","drift"]):
    for m in models:
        names=J[(J.model==m)&(J.condition==cond)&(J.budget==5)].task
        ary=np.asarray([R["V6"][n]["accuracy_by_step"] for n in names])*100
        x=np.arange(ary.shape[1]);ax.plot(x,ary.mean(0),color=M[m],label=labels[m]);ax.fill_between(x,ary.min(0),ary.max(0),color=M[m],alpha=.10)
    ax.set(title=cond.title(),xlabel="Replay checkpoint",ylabel="Accuracy (%)",ylim=(0,103));grid(ax);ax.legend(frameon=False,fontsize=8)
save(f,"protected_accuracy_trajectories","Study C / protected",foot("V6")+", 12 matched configurations per curve","Shaded regions are observed configuration ranges, not confidence intervals. Temporal averaging reveals differences that a final-checkpoint metric misses.","Main paper")
# 26 protected group distributions
f,ax=new("Protected group-level robustness distributions","Study C | All 50 numeric groups, equal weighting across five conditions and 12 configurations")
q=G[G.budget==5].groupby(["model","group"]).final.mean().unstack("model")*100
parts=ax.violinplot([q[m] for m in models],showmeans=True,showextrema=True)
for i,b in enumerate(parts["bodies"]):b.set_facecolor(M[models[i]]);b.set_alpha(.4)
for i,m in enumerate(models):
    ax.scatter(i+1+np.linspace(-.12,.12,len(q)),q[m].sample(frac=1,random_state=123),s=12,color=M[m],alpha=.75)
ax.set_xticks([1,2,3],[labels[m] for m in models]);ax.set_ylabel("Group-averaged final accuracy (%)");grid(ax)
save(f,"protected_group_violin","Study C / protected","protected_groups.csv + protected_jobs.csv","Each point is a reserved numeric group aggregated across configurations and conditions; groups are paired, and cross-fault seed independence remains uncertified.","Main paper")
# 27 protected paired ECDF
f,ax=new("Distribution of paired protected improvements","Study C | Fifty reserved numeric groups, B=5, no resampling of individual windows")
qq=G[G.budget==5].groupby(["group","condition","model"]).final.mean().unstack()
contr=[("Drift-trained − clean / drift",100*(qq.xs("drift",level="condition").drift-qq.xs("drift",level="condition").clean)),("Routed − clean / all",100*(q.route-q.clean)/100),("Routed − drift-trained / all",q.route-q.drift)]
# q is already in percent; route-clean should remain percent
contr[1]=(contr[1][0],q.route-q.clean)
for i,(label,v) in enumerate(contr):ax.step(np.sort(v),np.arange(1,len(v)+1)/len(v),where="post",label=label,color=C[i])
ax.axvline(0,color="#333",ls="--");ax.set(xlabel="Paired final-accuracy gain (pp)",ylabel="Empirical cumulative fraction");grid(ax);ax.legend(frameon=False,loc="center right")
save(f,"protected_paired_ecdf","Study C / protected","protected_groups.csv + protected_jobs.csv","The empirical CDF shows heterogeneity of within-group improvements. The small routed-versus-drift difference is on a much smaller scale than robustness gains.")
# 28 budget gain map
f,ax=new("Where five paid acquisitions add value","Study C | Protected, matched configurations, B=5 entropy versus B=0 fixed")
piv=J.groupby(["model","condition","budget"]).final_accuracy.mean().unstack("budget")
z=(piv[5]-piv[0]).unstack("condition").reindex(index=models,columns=conditions)*100
heat(ax,z,[labels[m] for m in models],clabels,f,True,label="Final accuracy gain (pp)")
save(f,"protected_acquisition_delta_heatmap","Study C / protected","protected_jobs.csv","Both policy and budget change in this comparison; it is not a pure policy-effect ablation. Cost gains vary substantially by operating condition.","Main paper")
# 29 final trajectory early tradeoff
f,ax=new("Final accuracy is not the whole diagnostic trajectory","Study C | Protected condition/configuration pairs, B=5")
for m in models:
    ss=J[(J.model==m)&(J.budget==5)]
    ax.scatter(ss.trajectory_accuracy*100,ss.final_accuracy*100,s=25,color=M[m],alpha=.45,label=labels[m])
    for i,cond in enumerate(conditions):
        g=ss[ss.condition==cond];ax.scatter(g.trajectory_accuracy.mean()*100,g.final_accuracy.mean()*100,marker="D",s=60,color=M[m],edgecolor="#222",lw=.5)
ax.plot([0,100],[0,100],ls="--",color="#777");ax.set(xlabel="Mean trajectory accuracy (%)",ylabel="Final accuracy (%)",xlim=(15,100),ylim=(10,100));grid(ax);ax.legend(frameon=False)
save(f,"protected_trajectory_final_map","Study C / protected","protected_jobs.csv","Each circle is a configuration-condition evaluation, diamonds are model-condition means. Repeated groups preclude treating circles as independent samples.")
# 30 protected architecture drift differential
f,ax=new("Protected drift improvements across every backbone and seed","Study C | B=5, sensor drift, matched seed and architecture")
pv=J[(J.budget==5)&(J.condition=="drift")].pivot(index=["free","architecture","seed"],columns="model",values="final_accuracy")*100
for i,(k,row) in enumerate(pv.iterrows()):
    ax.plot([row.clean,row.drift],[i,i],color="#B7C2CC",lw=1.6);ax.scatter(row.clean,i,color=M["clean"],s=35);ax.scatter(row.drift,i,color=M["drift"],s=35);ax.scatter(row.route,i,marker="D",color=M["route"],s=35)
ax.set_yticks(range(len(pv)),[f"{int(f)} / {'TF' if a=='transformer' else a.upper()} / s{int(s)}" for f,a,s in pv.index]);ax.invert_yaxis();ax.set_xlabel("Final accuracy (%)");grid(ax,"x")
ax.legend(handles=[Line2D([0],[0],marker="D" if m=="route" else "o",color=M[m],ls="",label=labels[m]) for m in models],frameon=False,loc="upper center",bbox_to_anchor=(.5,1.06),ncol=3)
save(f,"protected_seed_drift_dumbbell","Study C / protected","protected_jobs.csv","The drift-trained benefit over the clean model is positive in each of the 12 protected configurations; routed performance is usually close to the drift-trained expert.","Main paper")
# 31 protected routing tradeoff by operating condition
f,ax=new("Routing's benefit comes chiefly from clean operation","Study C | B=5, matched within configuration")
pv=J[J.budget==5].pivot(index=["condition","free","architecture","seed"],columns="model",values="final_accuracy")
for i,c in enumerate(conditions):
    q=(pv.xs(c,level="condition").route-pv.xs(c,level="condition").drift)*100
    ax.scatter(q,np.full(len(q),i)+np.linspace(-.12,.12,len(q)),s=28,color=C[0],alpha=.65);ax.scatter(q.mean(),i,marker="D",s=95,color=C[2],edgecolor="#222",lw=.5)
ax.axvline(0,color="#333",ls="--");ax.set_yticks(range(5),clabels);ax.invert_yaxis();ax.set_xlabel("Routed minus drift-trained final accuracy (pp)");grid(ax,"x")
save(f,"protected_routing_condition_strip","Study C / protected","protected_jobs.csv","Dots are 12 matched configurations per condition, diamonds are means. The clean advantage dominates the modest equally weighted overall routing gain.","Main paper")
# 32 protected group bootstrap all contrasts
f,ax=new("Protected paired effects by condition","Study C | 20,000 paired numeric-group bootstrap resamples, B=5")
rng=np.random.default_rng(20261214); idx=rng.integers(0,50,size=(20000,50))
qq=G[G.budget==5].groupby(["group","condition","model"]).final.mean().unstack()
records=[]
for cond in conditions:
    a=qq.xs(cond,level="condition").sort_index()
    for m,n in [("drift","clean"),("route","drift")]:
        x=100*(a[m]-a[n]).to_numpy();b=x[idx].mean(axis=1);lo,hi=np.quantile(b,[.025,.975]);records.append((cond,m,n,x.mean(),lo,hi))
df=pd.DataFrame(records,columns=["condition","model","comparator","mean_pp","low_pp","high_pp"])
df.to_csv(DATA/"atlas_protected_bootstrap.csv",index=False)
for i,c in enumerate(conditions):
    for j,m in enumerate(["drift","route"]):
        r=df[(df.condition==c)&(df.model==m)].iloc[0];y=i+(j-.5)*.25
        ax.errorbar(r.mean_pp,y,xerr=[[r.mean_pp-r.low_pp],[r.high_pp-r.mean_pp]],fmt="o",capsize=3,color=C[j],label=["Drift vs clean","Route vs drift"][j] if i==0 else None)
ax.axvline(0,color="#333",ls="--");ax.set_yticks(range(5),clabels);ax.invert_yaxis();ax.set_xlabel("Final accuracy contrast (pp), descriptive 95% interval");grid(ax,"x");ax.legend(frameon=False,loc="center right")
save(f,"protected_condition_forest","Study C / protected","protected_groups.csv; paired bootstrap, seed 20261214","Resampling unit is the numeric group (n=50), shared across configurations and models. Intervals are descriptive, not independent external validation.","Main paper")

# 33 V5 physical graph controls, separate from V6
ss=D["V5"];ss=ss[(ss.dataset=="chambers")&(ss.free==4)&(ss.policy=="entropy")&(ss.budget==2)&(ss.stress=="clean")]
f,ax=new("Structural projection versus matched graph controls","Study C | V5 measured Chambers, four free sensors + two paid acquisitions")
order=["tcn","self_only","shuffled_projection","physical_projection"]
for i,k in enumerate(order):
    v=ss[ss.kind==k].macro_f1*100
    ax.scatter(v,np.full(len(v),i)+np.linspace(-.12,.12,len(v)),s=40,color=C[i])
    ax.scatter(v.mean(),i,marker="D",s=105,color=C[i],edgecolor="#222",lw=.8)
ax.set_yticks(range(4),["Plain TCN","Self-only","Shuffled graph","Physical graph"]);ax.invert_yaxis();ax.set_xlabel("Macro F1 (%)");grid(ax,"x")
save(f,"v5_structural_projection_controls","Study C / V5",foot("V5"),"Each point is a seed; diamonds are three-seed means. The physical projection fails to establish superiority over the non-graph baselines.")
# 34 protected detection sweep post-hoc, no selected thresholds
f,axes=new("Detection operating curves: a descriptive sensitivity check","Study C | Protected outcomes, B=5; no threshold selection or additional certificate","two")
for ax,cond in zip(axes,["clean","drift"]):
    for m in models:
        n=J[(J.model==m)&(J.condition==cond)&(J.budget==5)].task
        a=[R["V6"][x]["detection_thresholds"] for x in n]
        thresholds=sorted(a[0],key=float)
        x=np.array([np.mean([r[t]["nominal_false_alarm"] for r in a])*100 for t in thresholds])
        y=np.array([np.mean([r[t]["fault_sensitivity"] for r in a])*100 for t in thresholds])
        ax.plot(x,y,"o-",color=M[m],label=labels[m],markersize=3)
    ax.set(title=cond.title(),xlabel="Nominal false-alarm rate (%)",ylabel="Fault sensitivity (%)",xlim=(-3,103),ylim=(0,103));grid(ax);ax.legend(frameon=False,fontsize=8)
save(f,"protected_detection_operating_curves","Study C / protected",foot("V6")+", detection_thresholds","Descriptive post-hoc curves of already recorded thresholds, not a conventional independent ROC analysis. No operating point is selected from protected data.")
# 35 revision sensitivity, on development only
f,axes=new("Stability constraints suppress revisions at a diagnostic cost","Study C | V6 development, 8 free sensors, routed, entropy B=5, clean","two")
sel=[m for m in R["V6"].values() if m.get("variant")=="route" and m.get("split")=="dev" and m.get("subset")==0 and m.get("free")==8 and m.get("budget")==5 and m.get("stress")=="clean" and m.get("policy")=="entropy"]
keys=[k for k in sel[0]["revision"] if k.endswith("_1")];keys=sorted(keys,key=lambda k:float(k.split("_")[0]))
for i,stab in enumerate([1,2,3]):
    ks=[k.split("_")[0]+"_"+str(stab) for k in keys]
    z=np.array([[np.mean([m["revision"][k][v] for m in sel]) for k in ks] for v in ["harmful","final_accuracy","mean_accuracy"]])
    axes[0].plot(z[0],100*z[1],"o-",color=C[i],label=f"Stability {stab}")
    axes[1].plot([float(k.split("_")[0]) for k in ks],100*z[2],"o-",color=C[i],label=f"Stability {stab}")
axes[0].set(xlabel="Mean harmful revisions per evaluation",ylabel="Final accuracy (%)")
axes[1].set(xlabel="Revision confidence threshold",ylabel="Mean trajectory accuracy (%)")
for ax in axes:grid(ax);ax.legend(frameon=False,fontsize=8)
save(f,"v6_revision_tradeoff_paths","Study C / V6",foot("V6")+", revision","Development-only sensitivity view of the stored confidence and stability grid. Stronger restrictions can lower harmful revisions while delaying or degrading diagnosis.")
# 36 prevalence weighting
f,ax=new("Routing advantage depends on operating-condition prevalence","Study C | Scenario reweighting of protected B=5 condition means; not a deployment estimate")
means=J[J.budget==5].groupby(["model","condition"]).final_accuracy.mean().unstack()
x=np.linspace(0,1,101)
for m in models:
    y=means.loc[m,"clean"]*x+means.loc[m,conditions[1:]].mean()*(1-x)
    ax.plot(100*x,100*y,color=M[m],label=labels[m],lw=2)
ax.axvline(20,ls="--",color="#888",lw=1);ax.text(21.5,42,"Equal-condition weighting",fontsize=9,color="#667788")
ax.set(xlabel="Assumed clean-operation prevalence (%)",ylabel="Reweighted final accuracy (%)");grid(ax);ax.legend(frameon=False,loc="lower right")
save(f,"protected_prevalence_sensitivity","Study C / protected","protected_jobs.csv; arithmetic reweighting of means","The four corruption conditions are equally weighted within the non-clean fraction. This is a hypothetical weighting sensitivity analysis, not measured deployment prevalence or a newly tuned policy.")

pdf.close()
pd.DataFrame(pages).to_csv(ROOT/"FIGURE_INDEX.csv",index=False)
print(f"Created {len(pages)} figures; raw report counts: "+str({k:len(v) for k,v in R.items()}))
