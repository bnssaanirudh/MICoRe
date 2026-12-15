"""V6: targeted exploratory reliability, measured sequences, frozen optional confirmation."""
import argparse, json, math, time, traceback, os
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score, balanced_accuracy_score
import v5, v3_1 as v3, dense_v2 as dense, campaign as c, data
from prepare import atomic, sha, check_prepared

SEEDS=(11,23,47)
CONFIG=[(f,k,s) for f,k in [(8,'tcn'),(8,'transformer'),(16,'tcn'),(16,'transformer'),(24,'tcn'),(33,'tcn')] for s in SEEDS]
STRESS=['clean','noise03','drop30','outage30','drift']
ORIGINAL_MASK=v5.train_masks
def drift_masks(raw,free,robust):
    if robust:
        b,l,d=raw.shape
        # Independent training-only ramp and step shifts, in normalized units.
        active=(torch.rand(b,1,1,device=raw.device)<.55)
        slope=torch.randn(b,1,d,device=raw.device)*.65
        t=torch.linspace(0,1,l,device=raw.device)[None,:,None]
        step=(t>torch.rand(b,1,1,device=raw.device)).float()
        raw=raw+active*slope*(.7*t+.3*step)
    return ORIGINAL_MASK(raw,free,robust)
class NoCache(v5.Hybrid):
    """Disable explicit paid cache; recurrent state and local purchased values remain."""
    def step(self,w,m,h,last,age,seen):
        return super().step(w,m,h,torch.zeros_like(last),torch.ones_like(age),torch.zeros_like(seen))
    def sequence(self,w,m,last,age,seen):
        return super().sequence(w,m,torch.zeros_like(last),torch.ones_like(age),torch.zeros_like(seen))
class NoRec(v5.Hybrid):
    """Reset recurrent state each checkpoint, retain explicit paid cache."""
    def step(self,w,m,h,last,age,seen):
        return super().step(w,m,torch.zeros_like(h),last,age,seen)
    def sequence(self,w,m,last,age,seen):
        b,t=w.shape[:2]
        f=v5.features(self.base,w.flatten(0,1),m.flatten(0,1)).reshape(b,t,-1)
        z=torch.cat([f,last,age,seen.float()],-1)
        h=self.mem(z.reshape(b*t,1,-1))[0][:,0].reshape(b,t,-1)
        return self.heads(f,h,last,age,seen)
class Route(nn.Module):
    """Causal shared-observation mixture: no condition identity or unobserved truth."""
    def __init__(self,clean,robust,fmask,threshold,sharp=12):
        super().__init__();self.clean=clean;self.robust=robust;self.width=clean.width+robust.width
        self.register_buffer('free',torch.as_tensor(fmask,dtype=torch.bool))
        self.threshold=threshold;self.sharp=sharp
    def quality(self,w,m):
        # Missing free readings and observed first differences. Never look at hidden values.
        m=m[:,:,self.free];x=w[:,:,self.free]
        missing=1-m.float().mean((1,2))
        valid=m[:,1:]&m[:,:-1]
        delta=torch.where(valid,(x[:,1:]-x[:,:-1]).abs(),0.)
        rough=delta.sum((1,2))/valid.sum((1,2)).clamp_min(1)
        return missing+rough
    def step(self,w,m,h,last,age,seen):
        a,ha=self.clean.step(w,m,h[:,:self.clean.width].contiguous(),last,age,seen)
        b,hb=self.robust.step(w,m,h[:,self.clean.width:].contiguous(),last,age,seen)
        q=torch.sigmoid((self.quality(w,m)-self.threshold)*self.sharp)[:,None]
        p=(1-q)*a[0].softmax(-1)+q*b[0].softmax(-1)
        # Use the robust conditional measurement model for all hypothetical queries.
        det=(1-q[:,0])*a[3].sigmoid()+q[:,0]*b[3].sigmoid()
        return (p.clamp_min(1e-8).log(),b[1],b[2],torch.logit(det.clamp(1e-6,1-1e-6)),b[4],b[5]),torch.cat([ha,hb],-1)
class Physical(nn.Module):
    """Within each measured sequence, masked recurrent prefix plus explicit paid cache.
    Optional adjacency projection, conditional next-checkpoint forecast; not physical laws."""
    def __init__(self,d,k,adj=None,rec=True,width=64):
        super().__init__();self.d=d;self.k=k;self.rec=rec;self.width=width
        self.register_buffer('A',torch.eye(d) if adj is None else torch.as_tensor(adj,dtype=torch.float32).clone())
        self.A.div_(self.A.sum(1,keepdim=True).clamp_min(1))
        self.local=nn.Sequential(nn.Linear(7*d,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.gru=nn.GRUCell(width,width)
        self.cls=nn.Linear(width,k);self.fore=nn.Linear(width,d);self.cur=nn.Linear(width,d)
    def step(self,x,m,h,last,seen):
        x=torch.where(m,x,0.);mf=m.float()
        avg=x.sum(1)/mf.sum(1).clamp_min(1)
        z=torch.cat([x[:,-1],mf[:,-1],avg,mf.mean(1),avg@self.A.T,last,seen.float()],-1)
        f=self.local(z);h=self.gru(f,h if self.rec else torch.zeros_like(h))
        return self.cls(h),self.fore(h),self.cur(h),h

def physical_forward(model,x,free,budget=0,policy='fixed',train=False,robust=False,seed=11):
    # Windows are independent episodes; no labels or truth influence acquisition.
    b,l,d=x.shape;device=x.device;free=torch.as_tensor(free,device=device,dtype=torch.bool)
    valid=torch.isfinite(x);x=torch.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
    if robust:
        rng=torch.rand(b,1,1,device=device)
        valid &= ~((rng<.25)&(torch.rand_like(x)<.3))
        x=x+(rng>=.25)*(rng<.5)*torch.randn_like(x)*.3
        x=x+(rng>=.5)*(rng<.75)*torch.randn(b,1,d,device=device)*.5*torch.linspace(0,1,l,device=device)[None,:,None]
    m=valid&free[None,None];v=torch.where(m,x,0.)
    h=torch.zeros(b,model.width,device=device);last=torch.zeros(b,d,device=device);seen=torch.zeros_like(last,dtype=torch.bool)
    paid=torch.where(~free)[0];spent=torch.zeros(b,device=device,dtype=torch.long);ps=[];fore=[];rows=torch.arange(b,device=device)
    ends=list(range(5,l+1,5))
    if not ends or ends[-1]!=l:ends.append(l)
    rng=np.random.default_rng(seed)
    for t,e in enumerate(ends):
        w=v[:,max(0,e-20):e];mm=m[:,max(0,e-20):e]
        log,pred,cur,hn=model.step(w,mm,h,last,seen)
        # At most one current scalar per checkpoint; budget evenly spaced.
        buy=(budget*(t+1)//len(ends)>budget*t//len(ends))
        if len(paid) and buy:
            if train or policy=='random':j=torch.as_tensor(rng.integers(len(paid),size=b),device=device)
            elif policy=='fixed':j=spent%len(paid)
            else:
                # Conditional plug-in sensitivity: predicted reading, not hidden truth.
                # Two perturbations around current estimate, shortlist not required for small D.
                scores=[]
                for ch in paid:
                    pp=[]
                    for delta in [-1.,1.]:
                        ww=w.clone();mask=mm.clone();ww[:,-1,ch]=cur[:,ch]+delta;mask[:,-1,ch]=True
                        o,*_=model.step(ww,mask,h,last,seen);pp.append(o.softmax(-1))
                    p0,p1=pp;avg=(p0+p1)/2
                    scores.append(v5.entropy(avg)-(v5.entropy(p0)+v5.entropy(p1))/2)
                j=torch.stack(scores,1).argmax(1)
            ch=paid[j];ok=valid[rows,e-1,ch]
            # Clone before modifying a view used by autograd in training.
            v=v.clone();m=m.clone();v[rows,e-1,ch]=torch.where(ok,x[rows,e-1,ch],0.);m[rows,e-1,ch]=ok
            w=v[:,max(0,e-20):e];mm=m[:,max(0,e-20):e]
            log,pred,cur,hn=model.step(w,mm,h,last,seen);spent+=1
            new=m[:,e-1]&~free[None]
            last=torch.where(new,v[:,e-1],last);seen=seen|new
        h=hn;ps.append(log)
        if t+1<len(ends):
            target=x[:,ends[t+1]-1];mask=valid[:,ends[t+1]-1]
            fore.append(((pred-target).square()*mask).sum()/mask.sum().clamp_min(1))
    return torch.stack(ps,1),spent,torch.stack(fore).mean() if fore else x.new_zeros(())

def physical_train(model,x,y,free,seed,epochs,device,deadline,p,balanced,robust):
    c.seed(seed);opt=torch.optim.AdamW(model.parameters(),lr=.001);x=torch.as_tensor(x,device=device);y=torch.as_tensor(y,device=device)
    counts=torch.bincount(y,minlength=model.k).float()
    if (counts==0).any():raise ValueError('missing fitting class')
    weight=(counts.mean()/counts).sqrt() if balanced else None
    history=[]
    for ep in range(epochs):
        model.train();total=0.
        for ii in torch.randperm(len(x),device=device).split(128):
            c.check(deadline);b=int(torch.randint(0,3,()).item()) if not np.all(free) else 0
            log,_,fc=physical_forward(model,x[ii],free,b,train=True,robust=robust,seed=seed+ep+int(ii[0]))
            lab=y[ii,None].expand(-1,log.shape[1])
            loss=F.cross_entropy(log.flatten(0,1),lab.flatten(),weight=weight)+.1*fc
            if not torch.isfinite(loss):raise RuntimeError('nonfinite physical loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=float(loss.detach())*len(ii)
        history.append({'epoch':ep+1,'loss':total/len(x)});atomic(p/'epochs.json',history)
        torch.save({'model':model.state_dict()},p/'model.tmp');(p/'model.tmp').replace(p/'model.pt')
    return model.eval()
@torch.no_grad()
def physical_eval(model,x,y,g,free,b,policy,condition,seed,device,deadline):
    rng=np.random.default_rng(seed+552);x=x.copy()
    if condition=='noise03':x+=rng.normal(0,.3,x.shape).astype(np.float32)
    elif condition=='drop30':x[rng.random(x.shape)<.3]=np.nan
    elif condition=='drift':x+=rng.normal(0,.5,(len(x),1,x.shape[-1])).astype(np.float32)*np.linspace(0,1,x.shape[1],dtype=np.float32)[None,:,None]
    prob=[];cost=[];fc=[]
    for i in range(0,len(x),256):
        c.check(deadline);log,sp,f=physical_forward(model,torch.as_tensor(x[i:i+256],device=device),free,b,policy,seed=seed+i);prob.append(log.softmax(-1).cpu().numpy());cost.append(sp.cpu().numpy());fc.append(float(f))
    pr=np.concatenate(prob);co=np.concatenate(cost);z=pr[:,-1].argmax(-1)
    return dict(accuracy=float((z==y).mean()),macro_f1=float(f1_score(y,z,labels=np.arange(model.k),average='macro',zero_division=0)),balanced_accuracy=float(balanced_accuracy_score(y,z)),trajectory=float((pr.argmax(-1)==y[:,None]).mean()),cost=float(co.mean()),forecast_batch_mean_mse=float(np.mean(fc)),n=len(y),groups=len(np.unique(g)),class_support=np.bincount(y,minlength=model.k).tolist()),dict(prob=pr,y=y,group=np.asarray(g,dtype=str),cost=co)

def protected(repo,ids):
    # Explicitly separate from exploratory dense.load. No access unless confirm flag.
    root=repo/'data/derived/tep_rieth2017';X=[];Y=[];G=[]
    for kind,lo,nc in [('FaultFree',0,1),('Faulty',1,20)]:
        stem=f'TEP_{kind}_Testing';m=json.loads((root/(stem+'.json')).read_text());cols=m['columns']
        a=np.memmap(root/(stem+'.f32'),dtype='<f4',mode='r',shape=(len(cols),m['nrow']))
        idx=data.key_index(a,cols,nc,lo,960);ch=[cols.index(k) for k in data.S+data.G]
        for j in range(nc):
            for g in ids:
                X.append(a[np.ix_(ch,idx[j,g-1,140:400])].T.copy());Y.append(j+lo);G.append(g)
        del a,idx
    return np.asarray(X,np.float32),np.asarray(Y),np.asarray(G)

def main():
    ap=argparse.ArgumentParser()
    for k in ['repo','prepared','v3','v5','out']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--hydraulic',type=Path,default=Path('/root/micore_v5_hydraulic.zip'))
    ap.add_argument('--hours',type=float,default=3);ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--physical-epochs',type=int,default=25)
    ap.add_argument('--confirm',action='store_true');a=ap.parse_args()
    device=c.devcheck();check_prepared(a.repo,a.prepared)
    start=time.monotonic();deadline=start+a.hours*3600-45;out=a.out;out.mkdir(parents=True,exist_ok=True)
    run=json.loads((a.v5/'run.json').read_text())
    if run['runner_sha']!=sha(Path(v5.__file__)) or run['prepared_sha']!=sha(a.prepared) or run['v3_scaler_sha']!=sha(a.v3/'scaler.npz'):raise ValueError('V5 source provenance mismatch')
    if json.loads((a.v5/'summary.json').read_text())['status']!='finished_scheduled_jobs':raise ValueError('V5 prerequisite incomplete')
    for mod in [v3,c,dense,data]:
        mp=Path(mod.__file__)
        if run['scripts'].get(mp.name)!=sha(mp):raise ValueError('V5 dependency mismatch '+mp.name)
    hyd=a.v5/'hydraulic_source.json'
    if hyd.exists() and (not a.hydraulic.is_file() or sha(a.hydraulic)!=json.loads(hyd.read_text())['sha256']):raise ValueError('hydraulic source differs from V5')
    cfg=dict(version='6.0',v5_run=sha(a.v5/'run.json'),v3_run=sha(a.v3/'run.json'),scaler=sha(a.v3/'scaler.npz'),code=sha(Path(__file__)),epochs=a.epochs,physical_epochs=a.physical_epochs,fit=dense.FIT,gate=dense.GATE,dev=dense.DEV,confirmation_ids=list(range(451,501)),physical_source=sha(a.hydraulic) if a.hydraulic.is_file() else None)
    if (out/'run.json').exists() and json.loads((out/'run.json').read_text())!=cfg:raise ValueError('resume provenance mismatch')
    atomic(out/'run.json',cfg)
    ledger=json.loads((out/'ledger.json').read_text()) if (out/'ledger.json').exists() else [];done={j['task'] for j in ledger if j['status']=='complete'}
    def task(name,fn):
        c.check(deadline);p=out/name;p.mkdir(exist_ok=True)
        if name in done:
            m=json.loads((p/'COMPLETE.json').read_text())
            if not m or any(not (p/k).is_file() or sha(p/k)!=h for k,h in m.items()):raise ValueError('resume integrity '+name)
            return p
        t=time.monotonic();atomic(out/'active_task.json',dict(task=name,status='running'));print('START',name,flush=True)
        try:
            fn(p);files={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name not in ['COMPLETE.json','error.txt','model.tmp']}
            if not files:raise ValueError('no evidence')
            atomic(p/'COMPLETE.json',files);status='complete';msg=None;done.add(name)
        except c.Deadline:status='incomplete';msg='deadline'
        except Exception as exc:status='failed';msg=str(exc);(p/'error.txt').write_text(traceback.format_exc())
        rec=dict(task=name,status=status,seconds=time.monotonic()-t,message=msg);ledger.append(rec);atomic(out/'ledger.json',ledger);atomic(out/'active_task.json',rec);print(name,status,msg,flush=True)
        if status=='incomplete':raise c.Deadline(msg)
        if status=='failed':raise RuntimeError(name+': '+msg)
        return p
    def load_checked(model,p):
        m=json.loads((p/'COMPLETE.json').read_text())
        if sha(p/'model.pt')!=m['model.pt']:raise ValueError('checkpoint mismatch '+str(p))
        model.load_state_dict(torch.load(p/'model.pt',map_location=device,weights_only=True)['model']);return model.eval()
    def old(f,k,s,var,cls=v5.Hybrid):
        return load_checked(cls(k,'memory').to(device),a.v5/f'{var}_f{f}_{k}_s{s}_train')
    scale=np.load(a.v3/'scaler.npz');mu,sd=scale['mean'],scale['std']
    if not np.array_equal(scale['order'],v3.ORDER):raise ValueError('scaler order')
    def norm(x):return c.norm(x[:,:,v3.ORDER],mu,sd)
    def ev(m,f,k,s,var,arr,b,pol,stress='clean',sub=0,split='dev'):
        name=f'{var}_f{f}_{k}_s{s}_{split}_u{sub}_{pol}_b{b}_{stress}'
        def work(p):
            metrics,trace=v5.evaluate(m,*arr,f,sub,b,pol,'uniform',stress,s,device,deadline)
            metrics.update(variant=var,free=f,kind=k,seed=s,split=split,subset=sub,policy=pol,budget=b,stress=stress)
            atomic(p/'metrics.json',metrics);np.savez_compressed(p/'trace.npz',**trace)
        return task(name,work)
    status='failed'
    try:
        if not a.confirm and any(j['task'].startswith('confirm_') for j in ledger):raise ValueError('protected evaluation already opened; do not retune')
        if a.confirm:
            freeze=json.loads((out/'FROZEN_PROTOCOL.json').read_text())
            if freeze['run_sha']!=sha(out/'run.json') or freeze['ids']!=list(range(451,501)):raise ValueError('frozen protocol mismatch')
            for entry in freeze['entries']:
                for path,digest in entry['hashes'].items():
                    if sha(Path(path))!=digest:raise ValueError('frozen checkpoint changed')
            print('EXPLICIT PROTECTED EVALUATION',flush=True)
            xx,yy,gg=protected(a.repo,freeze['ids']);arr=(norm(xx),yy,gg)
            for entry in freeze['entries']:
                f,k,s=entry['f'],entry['kind'],entry['seed']
                clean=old(f,k,s,'memory');rob=load_checked(v5.Hybrid(k,'memory').to(device),out/f'drift_f{f}_{k}_s{s}_train')
                route=Route(clean,rob,v5.free_mask(f),entry['threshold']).to(device).eval()
                for var,m in [('confirm_clean',clean),('confirm_drift',rob),('confirm_route',route)]:
                    for stress in STRESS:
                        for b,pol in [(0,'fixed'),(5,'entropy')]:ev(m,f,k,s,var,arr,b,pol,stress,split='protected')
                del route,clean,rob
            status='finished_protected_evaluation'
        else:
            print('LOAD VERIFIED FIT/GATE/DEV ONLY',flush=True)
            tr=dense.load(a.repo,'training',dense.FIT,True);raw,y=v5.reconstruct(tr);del tr;raw=norm(raw)
            def split(src,ids):
                d=dense.load(a.repo,src,ids);return norm(d['x']),d['y'],d['group']
            ga=split('training',dense.GATE);dv=split('testing',dense.DEV)
            entries=[]
            # Full-information reference first: warm-start from strongest family, all sensors always free.
            for k,sourcef in [('tcn',33),('transformer',16)]:
                for s in SEEDS:
                    m=old(sourcef,k,s,'memory')
                    p=task(f'full52_{k}_s{s}_train',lambda p:v5.train_hybrid(m,raw,y,52,'full',s,a.epochs,device,deadline,p))
                    load_checked(m,p);ev(m,52,k,s,'full52',dv,0,'fixed');del m
            # Matched ablations and quality-aware routing for low-observability configs.
            for f,k,s in CONFIG:
                if f not in [8,16]:continue
                clean=old(f,k,s,'memory')
                for cls,var in [(NoCache,'nocache'),(NoRec,'norec')]:
                    m=old(f,k,s,'memory',cls)
                    # Same initialization and continued training for both ablations and control below.
                    p=task(f'{var}_f{f}_{k}_s{s}_train',lambda p:v5.train_hybrid(m,raw,y,f,'memory',s,a.epochs,device,deadline,p))
                    load_checked(m,p)
                    for b,pol in [(0,'fixed'),(5,'entropy'),(5,'fixed')]:ev(m,f,k,s,var,dv,b,pol)
                    del m
                m=old(f,k,s,'memory')
                p=task(f'cachecontrol_f{f}_{k}_s{s}_train',lambda p:v5.train_hybrid(m,raw,y,f,'memory',s,a.epochs,device,deadline,p));load_checked(m,p)
                for b,pol in [(0,'fixed'),(5,'entropy'),(5,'fixed')]:ev(m,f,k,s,'cachecontrol',dv,b,pol)
                del m
                # Matched continued robust control versus drift augmentation.
                for var,augment in [('robustcontrol',False),('drift',True)]:
                    m=old(f,k,s,'robust')
                    v5.train_masks=drift_masks if augment else ORIGINAL_MASK
                    try:p=task(f'{var}_f{f}_{k}_s{s}_train',lambda p:v5.train_hybrid(m,raw,y,f,'robust',s,a.epochs,device,deadline,p))
                    finally:v5.train_masks=ORIGINAL_MASK
                    load_checked(m,p)
                    for cond in STRESS:
                        for b,pol in [(0,'fixed'),(5,'entropy')]:ev(m,f,k,s,var,dv,b,pol,cond)
                    del m
                rob=load_checked(v5.Hybrid(k,'memory').to(device),out/f'drift_f{f}_{k}_s{s}_train')
                # Equal-weight clean and stress utility, threshold chosen exclusively on gate.
                scores={}
                for i,th in enumerate([.05,.15,.3,.5,.8,1.2]):
                    r=Route(clean,rob,v5.free_mask(f),th).to(device).eval();vals=[]
                    for cond in STRESS:
                        p=ev(r,f,k,s,f'route{i}',ga,0,'fixed',cond,split='gate')
                        vals.append(json.loads((p/'metrics.json').read_text())['final_accuracy'])
                    scores[i]=float(np.mean(vals))
                i=max(scores,key=scores.get);th=[.05,.15,.3,.5,.8,1.2][i]
                r=Route(clean,rob,v5.free_mask(f),th).to(device).eval()
                for sub in [0,1,2]:
                    if sub:r=Route(clean,rob,v5.free_mask(f,sub),th).to(device).eval()
                    for cond in STRESS if sub==0 else ['clean','drift']:
                        for b,pol in [(0,'fixed'),(5,'entropy')]:ev(r,f,k,s,'route',dv,b,pol,cond,sub)
                entries.append(dict(f=f,kind=k,seed=s,threshold=th,gate_scores={str(key):value for key,value in scores.items()},hashes={str(p):sha(p) for p in [a.v5/f'memory_f{f}_{k}_s{s}_train/model.pt',out/f'drift_f{f}_{k}_s{s}_train/model.pt']}))
                del r,clean,rob;torch.cuda.empty_cache()
            # Joint detector/revision using separate gate traces; no formal certificate.
            def combined(p):
                from itertools import product
                for e in entries:
                    f,k,s=e['f'],e['kind'],e['seed']
                    # Gate threshold selected above; get routed gate trace for that threshold.
                    i=[.05,.15,.3,.5,.8,1.2].index(e['threshold'])
                    gp=out/f'route{i}_f{f}_{k}_s{s}_gate_u0_fixed_b0_clean/trace.npz'
                    dp=out/f'route_f{f}_{k}_s{s}_dev_u0_fixed_b0_clean/trace.npz'
                    def score(z,th,st):
                        prob=z['prob'];det=z['det'];y=z['y'];pred=np.where(det>=th,prob[:,:,1:].argmax(-1)+1,0)
                        old=pred[:,0].copy();pending=old.copy();count=np.zeros(len(old),int);seq=[old.copy()]
                        for t in range(1,pred.shape[1]):
                            n=pred[:,t];count=np.where(n==pending,count+1,1);pending=n;old=np.where(count>=st,n,old);seq.append(old.copy())
                        pr=np.stack(seq,1);nom=y==0;fault=y!=0
                        return dict(final=float((pr[:,-1]==y[:,-1]).mean()),trajectory=float((pr==y).mean()),false_alarm=float((pr[nom]!=0).mean()),sensitivity=float((pr[fault]!=0).mean()),harmful=int(((pr[:,:-1]==y[:,1:])&(pr[:,1:]!=y[:,1:])).sum()))
                    with np.load(gp) as g,np.load(dp) as d:
                        candidates=[(th,st,score(g,th,st)) for th,st in product([.2,.4,.6,.8,.9],[1,2,3])]
                        th,st,gscore=max(candidates,key=lambda z:z[2]['sensitivity']-z[2]['false_alarm'])
                        atomic(p/f'f{f}_{k}_s{s}.json',dict(threshold=th,stability=st,gate=gscore,dev=score(d,th,st),dev_unrestricted=score(d,0,1)))
            task('joint_detection_revision',combined)
            # Measured sequences, split and normalization unchanged from V5.
            sets=[(name,*data.physical(a.repo,name)) for name in ['chambers','liuice']]
            if a.hydraulic.is_file():sets+=v5.hydraulic(a.hydraulic)
            inventory={}
            for name,tt,vv in sets:
                if set(tt['group'])&set(vv['group']):raise ValueError('physical group overlap')
                mean,std=c.scale_fit(tt['x']);xx=c.norm(tt['x'],mean,std);zz=c.norm(vv['x'],mean,std)
                d=xx.shape[-1];k=len(tt['classes']);free=np.arange(d)<max(2,d//3)
                graphs={'local':(None,False,False,False),'memory':(None,True,False,False),'balanced':(None,True,True,True)}
                if name=='chambers':
                    sig=tt['signature'];A=((sig.T@sig)>0).astype(np.float32);np.fill_diagonal(A,1);perm=np.random.default_rng(17).permutation(d)
                    graphs.update(physical=(A,True,True,True),shuffled=(A[perm][:,perm],True,True,True))
                for var,(adj,rec,bal,robust) in graphs.items():
                    for s in SEEDS:
                        c.seed(s);m=Physical(d,k,adj,rec).to(device)
                        prefix=f'physical_{name}_{var}_s{s}'
                        p=task(prefix+'_train',lambda p:physical_train(m,xx,tt['y'],free,s,a.physical_epochs,device,deadline,p,bal,robust));load_checked(m,p)
                        for b,pol,cond in [(0,'fixed',z) for z in ['clean','noise03','drop30','drift']]+[(2,z,'clean') for z in ['fixed','random','sensitivity']]:
                            def work(p):
                                metrics,trace=physical_eval(m,zz,vv['y'],vv['group'],free,b,pol,cond,s,device,deadline);metrics.update(dataset=name,variant=var,seed=s,policy=pol,budget=b,condition=cond);atomic(p/'metrics.json',metrics);np.savez_compressed(p/'trace.npz',**trace)
                            task(prefix+f'_{pol}_b{b}_{cond}',work)
                        del m
                # Explicit full-sensor reference trained with class balancing.
                for s in SEEDS:
                    c.seed(s);m=Physical(d,k).to(device);allfree=np.ones(d,bool);prefix=f'physical_{name}_full_s{s}'
                    p=task(prefix+'_train',lambda p:physical_train(m,xx,tt['y'],allfree,s,a.physical_epochs,device,deadline,p,True,False));load_checked(m,p)
                    def work(p):
                        metrics,trace=physical_eval(m,zz,vv['y'],vv['group'],allfree,0,'fixed','clean',s,device,deadline);atomic(p/'metrics.json',metrics);np.savez_compressed(p/'trace.npz',**trace)
                    task(prefix+'_fixed_b0_clean',work)
                inventory[name]=dict(train=len(xx),dev=len(zz),classes=tt['classes'],fit_groups=len(np.unique(tt['group'])),dev_groups=len(np.unique(vv['group'])))
                atomic(out/'physical_inventory.json',inventory)
            freeze=dict(run_sha=sha(out/'run.json'),ids=list(range(451,501)),entries=entries,primary='route vs clean vs drift; final accuracy, trajectory accuracy and cost; all seeds and all conditions reported; no selection on protected outcomes',note='Protected numeric IDs only; cross-fault simulator seed independence not certified. Do not retune on these outcomes.')
            if (out/'FROZEN_PROTOCOL.json').exists() and json.loads((out/'FROZEN_PROTOCOL.json').read_text())!=freeze:raise ValueError('frozen protocol already differs')
            atomic(out/'FROZEN_PROTOCOL.json',freeze)
            status='finished_exploratory_jobs'
    except c.Deadline:status='time_budget_reached'
    except Exception:(out/'fatal.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        comparisons={}
        for path in out.glob('*/metrics.json'):
            mm=json.loads(path.read_text())
            if 'groups' not in mm:continue
            variant=mm.get('variant')
            ref={'route':'robustcontrol','drift':'robustcontrol','nocache':'cachecontrol','norec':'cachecontrol','confirm_route':'confirm_clean','confirm_drift':'confirm_clean'}.get(variant)
            if not ref:continue
            rp=out/path.parent.name.replace(variant+'_',ref+'_',1)/'metrics.json'
            if not rp.exists():continue
            rr=json.loads(rp.read_text())
            if set(mm['groups'])!=set(rr['groups']) or abs(mm['final_cost']-rr['final_cost'])>1e-6:continue
            groups=sorted(mm['groups']);result={}
            for metric in ['final','trajectory','early']:
                delta=np.array([mm['groups'][g][metric]-rr['groups'][g][metric] for g in groups])
                rng=np.random.default_rng(2026);boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)*100
                result[metric]=dict(delta_pp=float(delta.mean()*100),descriptive_group_bootstrap_95_pp=np.quantile(boot,[.025,.975]).tolist(),groups=len(groups))
            comparisons[path.parent.name]=result
        atomic(out/'paired_descriptive.json',comparisons)
        atomic(out/'summary.json',dict(status=status,seconds_this_invocation=time.monotonic()-start,completed=len(done),failed_attempts=sum(x['status']=='failed' for x in ledger),incomplete_attempts=sum(x['status']=='incomplete' for x in ledger),protected_requested=a.confirm))
    if status=='failed':raise SystemExit(1)
    if status=='time_budget_reached':raise SystemExit(124)
if __name__=='__main__':main()
