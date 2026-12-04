"""Rebuild paper figures solely from archived MICoRe-FUSE executed prototype CSVs.
Historical KG supplement-only rows are explicitly a transcription, not a raw run.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source_results/MICoRe_FUSE_results'
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':9,'axes.titlesize':10,
                     'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.14,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':170})
C={'joint':'#185f78','independent':'#898989','view0':'#b67b35','view1':'#5d8560'}

m=pd.read_csv(SRC/'06_inductive_benchmark/per_seed_per_regime_metrics.csv')
methods=['joint','independent','view0','view1']
labels=['Joint fusion','Independent','Source 1','Source 2']
fig, ax=plt.subplots(1,2,figsize=(10.9,3.1),sharey=True)
for j,(col,label) in enumerate([('blind_any_intervention_AUPRC','Binary intervention AUPRC'),('blind_any_intervention_AUROC','Binary intervention AUROC')]):
    vals=m.groupby('method')[col].mean().reindex(methods)
    b=ax[j].barh(np.arange(4),vals,color=[C[v] for v in methods],height=.62)
    ax[j].set_yticks(np.arange(4),labels);ax[j].invert_yaxis();ax[j].set_xlim(0,1.06)
    ax[j].set_xlabel(label);ax[j].set_xticks([0,.25,.5,.75,1]);ax[j].grid(axis='x',alpha=.16)
    ax[j].set_axisbelow(True)
    for bar,val in zip(b,vals):ax[j].text(val+.013,bar.get_y()+bar.get_height()/2,f'{val:.4f}',va='center',fontsize=8)
fig.subplots_adjust(wspace=.3)
fig.savefig(FIG/'fuse_binary_detection.pdf');fig.savefig(FIG/'fuse_binary_detection.png');plt.close(fig)

p=m.pivot(index=['seed','regime'],columns='method',values='blind_any_intervention_AUPRC').reset_index()
p['delta']=p['joint']-p['independent']
fig, ax=plt.subplots(figsize=(9.6,3.4))
seed_vals=sorted(p.seed.unique())
markers=['o','s','^']
for i,s in enumerate(seed_vals):
    q=p[p.seed==s]
    ys=[f'Seed {s} / regime {r}' for r in q.regime]
    ax.scatter(q.delta*1000,ys,marker=markers[i],s=65,edgecolors='white',linewidths=.65,label=f'Seed {s}',zorder=3)
    for xv,y in zip(q.delta*1000,ys):ax.plot([0,xv],[y,y],color='#aaaaaa',linewidth=.8,zorder=1)
ax.axvline(0,color='black',linewidth=.9,linestyle='--')
ax.set_xlabel('Joint minus independent AUPRC (× 10⁻³)')
ax.set_xlim(-16,26);ax.grid(axis='x',alpha=.18);ax.legend(frameon=False,ncol=3,loc='lower right',fontsize=8)
fig.savefig(FIG/'fuse_paired_differences.pdf');fig.savefig(FIG/'fuse_paired_differences.png');plt.close(fig)

c=pd.read_csv(SRC/'08_conformal/null_alarm_montecarlo.csv')
fig, ax=plt.subplots(figsize=(9.4,3.8))
conditions=['exchangeable','instrument_mean_shift']
labels=['Exchangeable controls','Shifted instrument controls']
for ix,k in enumerate(conditions):
    vals=c.loc[c.condition==k,'alarm_rate'].to_numpy()
    jitter=np.linspace(-.15,.15,len(vals))
    ax.scatter(np.full(len(vals),ix)+jitter,vals*100,s=20,alpha=.5,zorder=2,color=['#185f78','#b67b35'][ix])
    ax.errorbar(ix,np.mean(vals)*100,yerr=np.std(vals,ddof=1)*100,fmt='D',ms=6,capthick=1.4,capsize=6,
                color='#111111',elinewidth=1.4,zorder=3)
    ax.text(ix+.20,np.mean(vals)*100,f'{np.mean(vals)*100:.1f}%',va='center',fontsize=10)
ax.axhline(10,color='#9c353a',linestyle='--',linewidth=1.4,label='Nominal 10%')
ax.set_xticks([0,1],labels);ax.set_ylabel('False-alarm rate (%)');ax.set_ylim(0,46)
ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,loc='upper left')
fig.savefig(FIG/'conformal_shift.pdf');fig.savefig(FIG/'conformal_shift.png');plt.close(fig)

stress=pd.read_csv(SRC/'07_stress/stress_metrics.csv')
piv=stress.pivot_table(index='shared_nuisance_sd',columns='missing_rate_requested',values='AUPRC',aggfunc='mean') if False else None
piv=stress.pivot_table(index=['missing_rate_requested','shared_nuisance_sd'],columns='method',values='AUPRC')
rate=sorted(stress.missing_rate_requested.unique()); nuisance=sorted(stress.shared_nuisance_sd.unique())
grid=np.empty((len(nuisance),len(rate)))
for i,n in enumerate(nuisance):
    for j,r in enumerate(rate):
        grid[i,j]=piv.loc[(r,n),'joint']-piv.loc[(r,n),'independent']
fig,ax=plt.subplots(figsize=(7.0,3.5))
from matplotlib.colors import TwoSlopeNorm
mx=max(.012,np.max(np.abs(grid)))
im=ax.imshow(grid*100,norm=TwoSlopeNorm(vmin=-mx*100,vcenter=0,vmax=mx*100),cmap='PuOr_r',aspect='auto')
ax.set_xticks(range(len(rate)),[f'{r*100:.0f}%' for r in rate]);ax.set_yticks(range(len(nuisance)),[str(n) for n in nuisance])
ax.set_xlabel('Requested source missingness rate');ax.set_ylabel('Shared nuisance standard deviation')
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        ax.text(j,i,f'{grid[i,j]*100:+.2f}',ha='center',va='center',fontsize=9,color='#111111')
cbar=fig.colorbar(im,ax=ax,shrink=.8,pad=.03);cbar.set_label('Joint − independent AUPRC (percentage points)')
fig.savefig(FIG/'missingness_nuisance_single_seed.pdf');fig.savefig(FIG/'missingness_nuisance_single_seed.png');plt.close(fig)

# Published in supplied KG manuscript supplement; original per-method model logs absent.
kg=np.array([.581,.926,.741,.313,.483,.512,.233,.447,.592,.758])
kgseeds=[11,23,37,41,53,67,79,83,97,101]
fig,ax=plt.subplots(figsize=(9,3.4))
ax.plot(range(len(kg)),kg,marker='o',color='#185f78',linewidth=1.5)
ax.axhline(np.mean(kg),linestyle='--',color='#9c353a',linewidth=1.3,label=f'Mean {np.mean(kg):.3f}')
ax.fill_between(range(len(kg)),np.mean(kg)-np.std(kg,ddof=1),np.mean(kg)+np.std(kg,ddof=1),color='#aaaaaa',alpha=.16,label='Mean ± 1 sample SD')
ax.set_xticks(range(len(kg)),kgseeds);ax.set_ylim(0,1);ax.set_xlabel('Reported MICoRe-KG seed');ax.set_ylabel('Reported mechanism support AUPRC')
ax.legend(frameon=False,ncol=2,loc='upper right');ax.grid(axis='y',alpha=.2)
fig.savefig(FIG/'historical_kg_seeds_reported.pdf');fig.savefig(FIG/'historical_kg_seeds_reported.png');plt.close(fig)

# Summary for generated source data: confirmed values only.
summary={
'FUSE binary method means':m.groupby('method')[['blind_any_intervention_AUPRC','blind_any_intervention_AUROC']].mean().to_dict('index'),
'mean binary intervention prevalence':float(m.drop_duplicates(['seed','regime']).prevalence.mean()),
'paired joint-independent mean AUPRC difference':float(p.delta.mean()),
'FUSE null alarm means':c.groupby('condition').alarm_rate.mean().to_dict(),
'KG seed list manuscript-reported only':dict(zip(kgseeds,kg.tolist()))
}
import json
(FIG/'FIGURE_PROVENANCE.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Generated',len(list(FIG.glob('*.pdf'))),'vector figures and source summary')
