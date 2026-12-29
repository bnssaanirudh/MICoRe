"""Regenerate supplementary diagnostic summary from consolidated aggregate CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generate(results,out):
    a=pd.read_csv(results/"consolidated_accuracy.csv")
    u=pd.read_csv(results/"consolidated_utility_beta2.csv")
    fam=["LR","HGB","ET","RF"];colors=["#0072B2","#D55E00","#009E73"]
    plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,ax=plt.subplots(1,2,figsize=(7.25,3.15),layout="constrained")
    i=np.arange(4)
    for k,(L,label) in enumerate([("A","TEP"),("C","Chambers"),("D","LiU-ICE")]):
        p=a[a.notebook==L].pivot(index="family",columns="head",values="accuracy").loc[fam]
        ax[0].bar(i+(k-1)*.24,100*(p["S+G"]-p["S"]),width=.22,label=label,color=colors[k])
    ax[0].axhline(0,color=".25",linewidth=.7);ax[0].set(xticks=i,xticklabels=fam,ylabel="Accuracy change (pp)",title="(a) Added-sensor effect")
    for k,(L,label) in enumerate([("C","Chambers"),("D","LiU-ICE")]):
        p=u[u.notebook==L].pivot(index="family",columns="method",values="utility").loc[fam]
        ax[1].bar(i+(k-.5)*.35,100*(p["G2S"]-p["B3"]),width=.32,label=label,color=colors[k+1])
    ax[1].axhline(0,color=".25",linewidth=.7);ax[1].set(xticks=i,xticklabels=fam,ylabel="G2S − B3 utility (pp)",title="(b) Descriptor gate vs posterior")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    fig.savefig(out,bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();generate(a.results,a.out)
