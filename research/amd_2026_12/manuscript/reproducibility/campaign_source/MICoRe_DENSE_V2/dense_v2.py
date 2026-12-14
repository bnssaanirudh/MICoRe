"""Dense exploratory TEP extension. Run from the verified FAST campaign directory."""
import argparse, json, os, pathlib, time, traceback, platform, sys
import numpy as np
import torch
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
import campaign as c
import data as d
from prepare import atomic, sha, check_prepared
P=pathlib.Path
FIT=list(range(201,301)); GATE=list(range(301,326)); DEV=list(range(326,351))
OFF=list(range(0,241,5)); ENDS=list(range(20,501,5)); SEEDS=[11,23,47,59,71]

def load(repo,source,ids,training=False):
    if (source,tuple(ids),training) not in [('training',tuple(FIT),True),('training',tuple(GATE),False),('testing',tuple(DEV),False)]:raise ValueError('split not permitted')
    root=repo/'data/derived/tep_rieth2017';N=500 if source=='training' else 960;onset=20 if source=='training' else 160
    n=len(ids)*21; X=np.empty((n*len(ENDS),d.WINDOW,52) if training else (n,d.WINDOW+OFF[-1],52),np.float32)
    Y=np.empty(len(X),np.int64);I=np.empty(len(X),np.int64); pos=0
    for kind,lo,nc in [('FaultFree',0,1),('Faulty',1,20)]:
        stem=f'TEP_{kind}_{source.title()}'; m=json.loads((root/(stem+'.json')).read_text());cols=m['columns'];a=np.memmap(root/(stem+'.f32'),dtype='<f4',mode='r',shape=(len(cols),m['nrow']));idx=d.key_index(a,cols,nc,lo,N);ch=[cols.index(k) for k in d.S+d.G]
        for j in range(nc):
            for g in ids:
                rows=idx[j,g-1]; seq=a[np.ix_(ch,rows)].T.copy(); label=j+lo
                if training:
                    for e in ENDS:
                        X[pos]=seq[e-d.WINDOW:e];Y[pos]=0 if e<=onset else label;I[pos]=g;pos+=1
                else:
                    X[pos]=seq[onset-d.WINDOW:onset+OFF[-1]];Y[pos]=label;I[pos]=g;pos+=1
        del a,idx
    assert pos==len(X)
    return dict(x=X,y=Y,group=I,free=len(d.S),classes=[str(i) for i in range(21)],channels=d.S+d.G)

def scaler(x):
    # Streaming moments: no multi-GiB float64 copy of all dense windows.
    sums=np.zeros(x.shape[-1]);sq=sums.copy();n=sums.copy()
    for i in range(0,len(x),2048):
        a=x[i:i+2048].reshape(-1,x.shape[-1]).astype(np.float64);ok=np.isfinite(a);a=np.where(ok,a,0);sums+=a.sum(0);sq+=(a*a).sum(0);n+=ok.sum(0)
    if (n==0).any():raise ValueError('unobserved channel')
    mu=sums/n;sd=np.sqrt(np.maximum(sq/n-mu*mu,0));return mu.astype(np.float32),np.where(sd>1e-6,sd,1).astype(np.float32)

def gate_features(p,old):
    # Only current probabilities and previous committed class. No true class, fault time, or group ID.
    z=p.argmax(1);r=np.arange(len(p)); top=np.sort(p,axis=1)[:,-2:];return np.column_stack([p,p[r,old],top[:,-1],top[:,-1]-top[:,-2],-(p*np.log(np.maximum(p,1e-9))).sum(1),np.eye(p.shape[1])[old],np.eye(p.shape[1])[z]])

def learn_gate(trace):
    p=trace['prob'];y=trace['y'];z=p.argmax(-1);X=[];Y=[]
    for th in [0,.5,.7,.9,2]:
        committed,_,_,_=c.revision(p,y,th)
        for t in range(1,p.shape[1]):
            old=committed[:,t-1];new=z[:,t];take=new!=old
            if not take.any():continue
            X.append(gate_features(p[take,t],old[take]));Y.append((new[take]==y[take,t]).astype(int)-(old[take]==y[take,t]).astype(int)+1)
    xx=np.concatenate(X); yy=np.concatenate(Y)
    if set(np.unique(yy))!={0,1,2}:raise ValueError('gate training missing utility class')
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500));model.fit(xx,yy);return model,{'training_rows':len(yy),'utility_class_counts':np.bincount(yy,minlength=3).tolist()}

def learned_replay(trace,model,margin):
    p=trace['prob'];y=trace['y'];z=p.argmax(-1);g=trace['group'];old=z[:,0].copy();out=[old.copy()];harm=[];benef=[]
    for t in range(1,p.shape[1]):
        new=z[:,t];pr=model.predict_proba(gate_features(p[:,t],old));go=(new!=old)&((pr[:,2]-pr[:,0])>=margin);nxt=np.where(go,new,old);harm.append(go&(old==y[:,t])&(nxt!=y[:,t]));benef.append(go&(old!=y[:,t])&(nxt==y[:,t]));old=nxt;out.append(old.copy())
    pred=np.stack(out,1);h=np.stack(harm,1);b=np.stack(benef,1);return {'margin':margin,'accuracy_by_step':(pred==y).mean(0).tolist(),'mean_accuracy':float((pred==y).mean()),'harmful':int(h.sum()),'beneficial':int(b.sum()),'groups_with_harm':len(np.unique(g[h.any(1)]))},pred

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=P,required=True);ap.add_argument('--prepared',type=P,required=True);ap.add_argument('--out',type=P,required=True);ap.add_argument('--hours',type=float,default=3);ap.add_argument('--epochs',type=int,default=20);a=ap.parse_args(); assert a.hours>0 and a.epochs>0
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic();deadline=start+a.hours*3600-30;ledger=[];status='failed'
    def task(name,fn):
        c.check(deadline);p=out/name;p.mkdir();t=time.monotonic();atomic(out/'active_task.json',{'task':name,'status':'running'});print('START',name,flush=True)
        try:result=fn(p);s='complete';msg=None
        except c.Deadline:result=None;s='incomplete';msg='deadline'
        except Exception as exc:result=None;s='failed';msg=str(exc);(p/'error.txt').write_text(traceback.format_exc())
        ledger.append(dict(task=name,status=s,seconds=time.monotonic()-t,message=msg));atomic(out/'ledger.json',ledger);atomic(out/'active_task.json',{'task':name,'status':s});print(name,s,msg,flush=True)
        if s=='incomplete':raise c.Deadline(msg)
        return result,s=='complete'
    try:
        device=c.devcheck();check_prepared(a.repo,a.prepared);c.OFFSETS=OFF
        atomic(out/'run.json',{'fit_ids':FIT,'gate_ids':GATE,'dev_ids':DEV,'reserved_ids':[351,500],'excluded_ids':[1,200],'offsets_samples':OFF,'train_window_ends':ENDS,'seeds':SEEDS,'epochs':a.epochs,'hours':a.hours,'torch':torch.__version__,'hip':torch.version.hip,'gpu':torch.cuda.get_device_name(0),'python':platform.python_version(),'prepared_sha256':sha(a.prepared),'scripts':{str(p):sha(p) for p in [P(__file__),P(c.__file__),P(d.__file__)]},'scientific_status':'exploratory_only'})
        print('LOAD DENSE DATA',flush=True);tr=load(a.repo,'training',FIT,True);ga=load(a.repo,'training',GATE);dv=load(a.repo,'testing',DEV);mu,sd=scaler(tr['x']);np.savez(out/'scaler.npz',mean=mu,std=sd);x=tr.pop('x');x-=mu;x/=sd;v=c.norm(dv.pop('x'),mu,sd);g=c.norm(ga.pop('x'),mu,sd)
        atomic(out/'data_counts.json',{'train_windows':len(x),'gate_episodes':len(g),'dev_episodes':len(v),'eval_points':len(OFF),'n_channels':x.shape[-1],'class_counts':np.bincount(tr['y'],minlength=21).tolist()})
        for seed in SEEDS:
            for kind in ['tcn','gru']:
                key=f'{kind}_{seed}';model,ok=task(key+'_train',lambda p:c.fit(x,tr['y'],21,tr['free'],kind,device,deadline,a.epochs,seed,p))
                if not ok:continue
                for budget in [0,5,19]:
                    for pol in (['fixed'] if budget==0 else ['fixed','random','entropy','decision']):
                        def evaluate(p):
                            m,t=c.evaluate(model,dv,v,pol,budget,device,deadline,seed);atomic(p/'metrics.json',m);np.savez_compressed(p/'trace.npz',**t)
                            if budget==0 or pol=='decision':
                                _,gt=c.evaluate(model,ga,g,pol,budget,device,deadline,seed);gate,meta=learn_gate(gt);joblib.dump(gate,p/'gate.joblib');np.savez_compressed(p/'gate_fit_trace.npz',**gt);r={};pred={}
                                for margin in [0,.05,.15,.3]:
                                    r[str(margin)],pred[str(margin)]=learned_replay(t,gate,margin)
                                atomic(p/'learned_gate.json',{'fit':meta,'results':r,'note':'trained on disjoint training-file groups; fixed utility margins, no dev tuning; not calibrated risk certificate'});np.savez_compressed(p/'learned_predictions.npz',**pred)
                        task(f'{key}_{pol}_b{budget}',evaluate)
                del model
                torch.cuda.empty_cache()
        status='finished_with_failures' if any(j['status']=='failed' for j in ledger) else 'finished_scheduled_jobs'
    except c.Deadline:status='time_budget_reached'
    except Exception:(out/'fatal.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:atomic(out/'summary.json',{'status':status,'seconds':time.monotonic()-start,'completed':sum(j['status']=='complete' for j in ledger),'failed':sum(j['status']=='failed' for j in ledger),'incomplete':sum(j['status']=='incomplete' for j in ledger),'scientific_status':'exploratory_only'})
    if status in ['failed','finished_with_failures']:raise SystemExit(1)
if __name__=='__main__':main()
