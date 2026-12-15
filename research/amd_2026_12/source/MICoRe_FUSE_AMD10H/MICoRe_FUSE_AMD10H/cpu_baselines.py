"""CPU-only Rieth reference baselines and headroom. Run before paying for GPU."""
import argparse, json, subprocess, pathlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from data import read_tep, TRAIN, DEV, OFFSETS, WINDOW
from prepare import sha, atomic, PIN, verify, DATASETS, check_prepared
P=pathlib.Path

def features(x):
    return np.concatenate((np.nan_to_num(x[:,-1]),np.nan_to_num(np.nanmean(x,1)),np.nan_to_num(np.nanstd(x,1)),np.isfinite(x).mean(1)),1)
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=P,required=True);p.add_argument('--prepared',type=P,required=True);p.add_argument('--out',type=P,required=True);a=p.parse_args();repo=a.repo.resolve();out=a.out;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise SystemExit('output directory not empty')
    prep=check_prepared(repo,a.prepared)
    tr=read_tep(repo,'training',TRAIN,train=True);dv=read_tep(repo,'testing',DEV);labels=np.repeat(dv['y'][:,None],len(OFFSETS),1);labels[:,np.array(OFFSETS)<=0]=0;ends=[WINDOW+o-OFFSETS[0] for o in OFFSETS];res={}
    with threadpool_limits(limits=4):
        for name,model_factory in [('logistic',lambda:LogisticRegression(max_iter=500,C=1.)),('hgb',lambda:HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=31,random_state=11))]:
            pred={}
            for cond,k in [('incumbent',tr['free']),('full_history',len(tr['channels']))]:
                X=features(tr['x'][:,:,:k]);sc=StandardScaler().fit(X);model=model_factory();model.fit(sc.transform(X),tr['y']);pr=np.stack([model.predict(sc.transform(features(dv['x'][:,e-WINDOW:e,:k]))) for e in ends],1);pred[cond]=pr
                res[f'{name}_{cond}']={'accuracy':(pr==labels).mean(0).tolist(),'macro_f1':[float(f1_score(labels[:,j],pr[:,j],labels=np.unique(labels[:,j]),average='macro',zero_division=0)) for j in range(len(ends))]}
            s=pred['incumbent']==labels;g=pred['full_history']==labels;res[f'{name}_headroom']={'beneficial':((~s)&g).sum(0).tolist(),'harmful':(s&(~g)).sum(0).tolist(),'oracle_accuracy':(s|g).mean(0).tolist(),'note':'truth-aware choice between two models, not deployable and not mathematical optimum'};np.savez_compressed(out/f'{name}_traces.npz',**pred,y=labels,group=dv['group']);atomic(out/'metrics.json',res)
    atomic(out/'provenance.json',{'repo_commit':PIN,'prepared_sha256':sha(a.prepared),'script_sha256':sha(P(__file__)),'status':'exploratory_only','train_groups':TRAIN,'dev_groups':DEV,'offsets':OFFSETS})
if __name__=='__main__':main()
