"""MICoRe-FUSE V5: raw-window residual memory, measured benchmarks, exploratory only."""
import argparse, hashlib, json, math, os, platform, time, traceback, zipfile, io
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import campaign as c
import dense_v2 as dense
import v3_1 as v3
import data as data
from prepare import atomic, sha, check_prepared

SEEDS=(11,23,47); FREE=(8,16,24,33); D=52; K=21; W=20
SUBS=[np.arange(D),np.r_[np.random.default_rng(704).permutation(33),np.arange(33,52)],np.r_[np.random.default_rng(1907).permutation(33),np.arange(33,52)]]
def free_mask(f,sub=0):
    return np.isin(np.arange(D),SUBS[sub][:f])
def features(net,x,m):
    _,_,z=net.encode_input(x,m)
    if net.kind=='tcn':return net.enc(z.transpose(1,2)).mean(-1)
    if net.kind=='gru':return net.enc(z)[0][:,-1]
    return net.enc(net.inp(z)+net.pos[:,:z.shape[1]])[:,-1]
class Hybrid(nn.Module):
    def __init__(self,kind='tcn',variant='memory',width=96):
        super().__init__();self.base=v3.Net(kind,width);self.variant=variant;self.width=width
        self.mem=nn.GRU(width+3*D,width,batch_first=True)
        self.res=nn.Linear(width,K);self.det=nn.Linear(width,1)
        self.cond=nn.Sequential(nn.Linear(2*width+3*D,width*2),nn.GELU(),nn.Linear(width*2,4*D))
        nn.init.zeros_(self.res.weight);nn.init.zeros_(self.res.bias)
        nn.init.zeros_(self.det.weight);nn.init.zeros_(self.det.bias)
    def heads(self,f,h,last,age,seen):
        log=self.base.cls(f);det=self.base.detect(f).squeeze(-1)
        if self.variant=='base':
            mu,ls=self.base.pred(f).chunk(2,-1)
            return log,mu,ls.clamp(-3,2),det,None,None
        log=log+self.res(h);det=det+self.det(h).squeeze(-1)
        # Forecast head does not backpropagate into diagnostic backbone or memory.
        mu,ls,fm,fl=self.cond(torch.cat([f.detach(),h.detach(),last,age,seen.float()],-1)).chunk(4,-1)
        return log,mu,ls.clamp(-3,2),det,fm,fl.clamp(-3,2)
    def step(self,w,m,h,last,age,seen):
        f=features(self.base,w,m)
        if self.variant=='base':nh=h
        else:nh=self.mem(torch.cat([f,last,age,seen.float()],-1)[:,None],h[None])[0][:,0]
        return self.heads(f,nh,last,age,seen),nh
    def sequence(self,w,m,last,age,seen):
        B,T=w.shape[:2]
        f=features(self.base,w.flatten(0,1),m.flatten(0,1)).reshape(B,T,-1)
        if self.variant=='base':h=torch.zeros_like(f)
        else:h=self.mem(torch.cat([f,last,age,seen.float()],-1))[0]
        return self.heads(f,h,last,age,seen)
def probability(o):return o[0].softmax(-1)
def nll(mu,ls,target,mask):
    target=torch.where(mask,target,mu.detach())
    return ((.5*(target-mu).square()*torch.exp(-2*ls)+ls)*mask).sum()/mask.sum().clamp_min(1)
def reconstruct(ds):
    x=ds['x'];n=len(dense.ENDS)
    if len(x)%n:raise ValueError('episode alignment')
    z=x.reshape(-1,n,W,D);g=ds['group'].reshape(-1,n);y=ds['y'].reshape(-1,n)
    if not (g==g[:,:1]).all() or not (y[:,0]==0).all() or not (y[:,1:]==y[:,1:2]).all():raise ValueError('episode labels')
    raw=np.concatenate([z[:,0],z[:,1:,-5:].reshape(len(z),-1,D)],1)
    if not np.array_equal(raw[:,5:20],z[:,1,:15],equal_nan=True):raise ValueError('overlap mismatch')
    return raw,y
def windows(x):
    return x.unfold(1,W,5).permute(0,1,3,2)
def prior_memory(x,m,free):
    # At checkpoint t, only purchases from checkpoints strictly before t enter memory.
    b,t,d=x.shape;ix=torch.arange(t,device=x.device)[None,:,None].expand(b,t,d)
    j=torch.where(m&~free[:,None],ix,-1).cummax(1).values
    j=torch.cat([torch.full_like(j[:,:1],-1),j[:,:-1]],1)
    seen=j>=0;last=torch.where(seen,x.gather(1,j.clamp_min(0)),0.)
    age=torch.where(seen,(ix-j).clamp(max=160)/160.,1.)
    return last,age,seen
def train_masks(raw,free,robust):
    B,L,D0=raw.shape;dev=raw.device
    finite=torch.isfinite(raw);obs=finite & free[:,None]
    x=torch.nan_to_num(raw,nan=0.,posinf=0.,neginf=0.)
    if robust:
        u=torch.rand(B,1,1,device=dev)
        # One coherent raw observation stream, including persistent channel outages.
        obs &= ~((u>=.5)&(u<.7)&(torch.rand(B,1,D0,device=dev)<.3))
        obs &= ~((u>=.7)&(u<.85)&(torch.rand_like(x)<.3))
        x=x+(u>=.85)*torch.randn_like(x)*.3
    ends=torch.arange(W-1,L,5,device=dev)
    # Mixture of sparse, no-paid, and denser current-only purchases.
    u=torch.rand(B,1,1,device=dev);rate=torch.where(u<.25,0.,torch.where(u<.9,.01+torch.rand_like(u)*.10,.5))
    buy=(torch.rand(B,len(ends),D0,device=dev)<rate)&~free[:,None]
    buy[:,0]=False
    ok=buy&finite[:,ends]
    if robust:ok &= torch.rand_like(ok,dtype=torch.float32)>.05
    obs[:,ends]|=ok
    cur=x[:,ends];last,age,seen=prior_memory(cur,obs[:,ends],free)
    return windows(x),windows(obs),last,age,seen
def train_hybrid(model,raw,y,free,variant,seed,epochs,device,deadline,p):
    c.seed(seed);robust=variant=='robust'
    # Freeze original diagnostic backbone for memory-only ablation. Robust variant fine-tunes it.
    for par in model.base.parameters():par.requires_grad_(robust or variant=='full')
    if variant=='full':
        model.variant='memory'
    params=[{'params':[p for p in model.base.parameters() if p.requires_grad],'lr':.00015 if robust else .001},
            {'params':[p for name,p in model.named_parameters() if not name.startswith('base.')],'lr':.001}]
    opt=torch.optim.AdamW(params);hist=[];x=torch.as_tensor(raw,device=device);lab=torch.as_tensor(y,device=device)
    bs=int(os.getenv('MICORE_V5_EP_BATCH','16'))
    masks=torch.as_tensor(np.stack([free_mask(free,j) if free<52 else np.ones(D,bool) for j in range(3)]),device=device)
    for ep in range(epochs):
        model.train()
        if variant=='memory':model.base.eval()
        loss_sum=0.;n=0
        for ii in torch.randperm(len(x),device=device).split(bs):
            c.check(deadline);a=x[ii];b=lab[ii]
            # Original subset for frozen backbone, alternative subsets included for robust tuning.
            f=masks[torch.randint(3,(len(ii),),device=device)] if robust and free<24 else masks[0].expand(len(ii),-1)
            w,m,last,age,seen=train_masks(a,f,robust)
            log,mu,ls,det,fm,fl=model.sequence(w,m,last,age,seen)
            target=w[:,:,-1];hidden=(~m[:,:,-1])&torch.isfinite(target)
            # Detection auxiliary is balanced within the batch; classifier uses all samples.
            positive=(b!=0);np0=(~positive).sum();np1=positive.sum()
            weights=torch.where(positive,b.numel()/(2*np1.clamp_min(1)),b.numel()/(2*np0.clamp_min(1)))
            loss=F.cross_entropy(log.flatten(0,1),b.flatten())+.15*(F.binary_cross_entropy_with_logits(det,positive.float(),reduction='none')*weights).mean()
            loss+=.15*nll(mu,ls,target,hidden)
            loss+=.08*nll(fm[:,:-1],fl[:,:-1],target[:,1:],torch.isfinite(target[:,1:]))
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            loss_sum+=float(loss.detach())*len(ii);n+=len(ii)
        hist.append({'epoch':ep+1,'loss':loss_sum/n});atomic(p/'epochs.json',hist)
        torch.save({'model':model.state_dict(),'variant':model.variant,'epoch':ep+1},p/'model.tmp');(p/'model.tmp').replace(p/'model.pt')
    return model.eval()
def load_dev_long(repo):
    # Only previously opened numeric DEV groups; extend duration, never reserved IDs.
    root=repo/'data/derived/tep_rieth2017';ids=dense.DEV
    X=[];Y=[];G=[]
    for kind,lo,nc in [('FaultFree',0,1),('Faulty',1,20)]:
        stem=f'TEP_{kind}_Testing';m=json.loads((root/(stem+'.json')).read_text());cols=m['columns']
        a=np.memmap(root/(stem+'.f32'),dtype='<f4',mode='r',shape=(len(cols),m['nrow']))
        idx=data.key_index(a,cols,nc,lo,960);ch=[cols.index(k) for k in data.S+data.G]
        for j in range(nc):
            for g in ids:
                X.append(a[np.ix_(ch,idx[j,g-1,140:960])].T.copy());Y.append(j+lo);G.append(g)
        del a,idx
    return np.asarray(X,np.float32),np.asarray(Y),np.asarray(G)
def entropy(p):return -(p*p.clamp_min(1e-9).log()).sum(-1)
def quota(t,T,b,when):
    if t==0:return 0
    span=min(8,T-1) if when=='early' else T-1
    if t>span:return 0
    if when=='pair':
        # Paired acquisition windows; exactly b queries, at most two per checkpoint.
        pairs=(b+1)//2
        if pairs==0:return 0
        k=(pairs*t)//span-(pairs*(t-1))//span
        return 2*k-(b%2 if k and (pairs*t)//span==pairs else 0)
    return (b*t+span-1)//span-(b*(t-1)+span-1)//span if when=='early' else b*t//span-b*(t-1)//span
@torch.no_grad()
def hypot(model,w,m,h,last,age,seen,base,channels):
    # channels B,N, return B,N,3 class probabilities, using only conditional Gaussian draws.
    B,N=channels.shape;dev=w.device
    i=torch.arange(B,device=dev).repeat_interleave(N*3);j=channels.reshape(-1).repeat_interleave(3)
    q=torch.tensor([-math.sqrt(3),0.,math.sqrt(3)],device=dev).repeat(B*N)
    vals=base[1][i,j]+base[2][i,j].exp()*q;ps=[]
    for start in range(0,len(i),2048):
        ii=i[start:start+2048];jj=j[start:start+2048];r=torch.arange(len(ii),device=dev)
        ww=w[ii].clone();mm=m[ii].clone();ww[r,-1,jj]=vals[start:start+2048];mm[r,-1,jj]=True
        o,_=model.step(ww,mm,h[ii],last[ii],age[ii],seen[ii]);ps.append(probability(o))
    return torch.cat(ps).reshape(B,N,3,K)
@torch.no_grad()
def choose_scores(model,w,m,h,last,age,seen,base,paid,used,policy,remaining_quota):
    B=len(w);dev=w.device;ch=paid[None].expand(B,-1)
    weights=torch.tensor([1/6,2/3,1/6],device=dev);p=probability(base)
    pp=hypot(model,w,m,h,last,age,seen,base,ch)
    info=entropy(p)[:,None]-(entropy(pp)*weights).sum(-1)
    decision=(pp.max(-1).values*weights).sum(-1)-p.max(-1).values[:,None]+.25*info
    if policy=='entropy':return info
    if policy=='decision' or remaining_quota<2:return decision
    # Genuine two-query same-checkpoint conditional planning.
    # First shortlist by one-step utility, then integrate 3 possible first outcomes,
    # recompute conditional second-query distribution, choose second from top single-step candidates.
    score=decision.masked_fill(used,-torch.inf);N=min(3,len(paid))
    top=score.topk(N,dim=1).indices;out=torch.full_like(score,-torch.inf)
    for k in range(N):
        a=top[:,k];ch1=paid[a];acc=torch.zeros(B,device=dev);rows=torch.arange(B,device=dev)
        for q,weight in zip([-math.sqrt(3),0.,math.sqrt(3)],[1/6,2/3,1/6]):
            ww=w.clone();mm=m.clone();ww[rows,-1,ch1]=base[1][rows,ch1]+q*base[2][rows,ch1].exp();mm[rows,-1,ch1]=True
            o,_=model.step(ww,mm,h,last,age,seen)
            pp2=hypot(model,ww,mm,h,last,age,seen,o,paid[top])
            u=(pp2.max(-1).values*weights).sum(-1)-.25*(entropy(pp2)*weights).sum(-1)
            ok=(top!=a[:,None])&~used.gather(1,top)
            # If no second choice remains, use first-query utility rather than invalid -inf.
            u=u.masked_fill(~ok,-torch.inf).max(1).values
            p1=probability(o);u=torch.where(torch.isfinite(u),u,p1.max(-1).values-.25*entropy(p1))
            acc+=weight*u
        out[rows,a]=acc
    return out.masked_fill(used,-torch.inf)
@torch.no_grad()
def replay(model,raw,y,fmask,budget,policy,when,stress,seed,device,deadline,return_extra=False):
    # Chunk outside this function; raw corruption stream is independent of policy.
    B,L,D0=raw.shape;dev=device
    x=torch.as_tensor(raw,device=dev);valid=torch.isfinite(x);rng=np.random.default_rng(seed+993);prng=np.random.default_rng(seed+11)
    if stress=='drop30':valid &= torch.as_tensor(rng.random(raw.shape)>=.3,device=dev)
    elif stress=='outage30':valid &= torch.as_tensor(rng.random((B,1,D0))>=.3,device=dev)
    elif stress=='noise03':x=x+torch.as_tensor(rng.normal(0,.3,raw.shape).astype('float32'),device=dev)
    elif stress=='drift':x=x+torch.as_tensor(rng.normal(0,.5,(B,1,D0)).astype('float32'),device=dev)*torch.linspace(0,1,L,device=dev)[None,:,None]
    free=torch.as_tensor(fmask,device=dev);paid=torch.where(~free)[0]
    m=valid&free[None,None];v=torch.where(m,x,0.);h=torch.zeros(B,model.width,device=dev);last=torch.zeros(B,D0,device=dev);age=torch.ones_like(last);seen=torch.zeros_like(last,dtype=torch.bool)
    spent=torch.zeros(B,dtype=torch.long,device=dev);ps=[];cs=[];ac=[];Bidx=torch.arange(B,device=dev)
    T=(L-W)//5+1; dets=[]; forecast=[]
    for t in range(T):
        c.check(deadline);e=W-1+t*5;w=v[:,e-W+1:e+1];mm=m[:,e-W+1:e+1]
        o,hn=model.step(w,mm,h,last,age,seen);used=torch.zeros(B,len(paid),dtype=torch.bool,device=dev)
        q=quota(t,T,budget,when);actions=np.full((B,max(budget,1)),-1,np.int16)
        for j in range(q):
            if len(paid)==0:break
            if policy=='fixed':score=-((torch.arange(len(paid),device=dev)[None]-spent[:,None])%len(paid)).float()
            elif policy=='random':score=torch.as_tensor(prng.random((B,len(paid))).astype('float32'),device=dev)
            else:score=choose_scores(model,w,mm,h,last,age,seen,o,paid,used,policy,q-j)
            score=score.masked_fill(used,-torch.inf);k=score.argmax(1);a=paid[k];eligible=(spent<budget)&torch.isfinite(score[Bidx,k])
            i=Bidx[eligible];aa=a[eligible];ok=valid[i,e,aa]
            v[i,e,aa]=torch.where(ok,x[i,e,aa],0.);m[i,e,aa]=ok;spent[i]+=1;used[i,k[eligible]]=True
            actions[eligible.cpu().numpy(),j]=aa.cpu().numpy();o,hn=model.step(w,mm,h,last,age,seen)
        ps.append(probability(o).cpu().numpy());cs.append(spent.cpu().numpy().copy());ac.append(actions)
        if return_extra:
            dets.append(o[3].sigmoid().cpu().numpy())
            if o[4] is not None and t+1<T:
                # Offline score only, no next raw observation enters planning or the state.
                target=x[:,e+5];ok=valid[:,e+5];z=(target-o[4])/o[5].exp()
                nll0=.5*z.square()+o[5]+.5*math.log(2*math.pi)
                forecast.append([float(torch.where(ok,nll0,0.).sum()),int(ok.sum()),int((ok&(z.abs()<=1.96)).sum())])
        # Commit exactly once after all queries. Only successful paid measurements are carried forward.
        new=m[:,e]&~free[None]
        last=torch.where(new,v[:,e],last);seen|=new;age=torch.where(new,torch.full_like(age,1/160),(age+1/160).clamp(max=1));h=hn
    result=(np.stack(ps,1),np.stack(cs,1),np.stack(ac,1))
    return (*result,np.stack(dets,1),np.asarray(forecast,dtype=np.float64).reshape(-1,3)) if return_extra else result
def report(p,cost,y,g):
    z=p.argmax(-1);ok=z==y;groups={}
    for k in np.unique(g):
        rows=g==k;groups[str(k)]={'final':float(ok[rows,-1].mean()),'trajectory':float(ok[rows].mean()),'early':float(ok[rows,1:9].mean())}
    nominal=y[:,-1]==0;fault=~nominal
    m={'accuracy_by_step':ok.mean(0).tolist(),'final_accuracy':float(ok[:,-1].mean()),'mean_accuracy':float(ok.mean()),'early_accuracy':float(ok[:,1:9].mean()),'final_cost':float(cost[:,-1].mean()),'nominal_false_alarm_trajectory':float((z[nominal]!=0).mean()) if nominal.any() else None,'prefault_false_alarm':float((z[:,0]!=0).mean()),'fault_detected_fraction':float((z[fault,1:]!=0).any(1).mean()) if fault.any() else None,'groups':groups}
    m['revision']={f'{th}_{st}':v3.stable(p,y,g,th,st) for th in [.0,.5,.7,.8,.9,.95] for st in [1,2,3]}
    return m
def evaluate(model,raw,labels,g,f,sub,budget,policy,when,stress,seed,device,deadline):
    mask=free_mask(f,sub) if f<52 else np.ones(D,bool)
    ps=[];cs=[];acts=[];dets=[];fore=[]
    for i in range(0,len(raw),64):
        p,cost,a,det,fc=replay(model,raw[i:i+64],labels[i:i+64],mask,budget,policy,when,stress,seed+i,device,deadline,True);ps.append(p);cs.append(cost);acts.append(a);dets.append(det);fore.append(fc)
    p=np.concatenate(ps);cost=np.concatenate(cs);a=np.concatenate(acts);y=np.repeat(labels[:,None],p.shape[1],1);y[:,0]=0
    m=report(p,cost,y,g);det=np.concatenate(dets);fc=np.concatenate(fore).sum(0)
    m['forecast_next_checkpoint']={'n_observations':int(fc[1]),'gaussian_nll':float(fc[0]/fc[1]) if fc[1] else None,'nominal_95_coverage':float(fc[2]/fc[1]) if fc[1] else None}
    m['detection_thresholds']={}
    nominal=y==0;fault=y!=0;fault_ep=labels!=0
    for th in [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95]:
        alarm=det>=th;z=np.where(alarm,p[:,:,1:].argmax(-1)+1,0)
        m['detection_thresholds'][str(th)]={'nominal_false_alarm':float(alarm[nominal].mean()) if nominal.any() else None,'fault_sensitivity':float(alarm[fault].mean()) if fault.any() else None,'fault_episode_detected':float(alarm[fault_ep,1:].any(1).mean()) if fault_ep.any() else None,'final_accuracy':float((z[:,-1]==y[:,-1]).mean()),'trajectory_accuracy':float((z==y).mean())}
    return m,dict(prob=p,cost=cost,y=y,group=g,actions=a,det=det)

def physical_report(model,ds,x,free,budget,policy,seed,device,deadline,stress='clean'):
    # Independent causal windows, not a persistent sensor subscription or intervention.
    rng=np.random.default_rng(seed+917);prng=np.random.default_rng(seed+3)
    ps=[];costs=[];acts=[];D0=x.shape[-1];paid=list(range(free,D0))
    for i in range(0,len(x),256):
        c.check(deadline);w=torch.as_tensor(x[i:i+256],device=device);valid=torch.isfinite(w)
        if stress=='drop30':valid &= torch.as_tensor(rng.random(w.shape)>=.3,device=device)
        if stress=='noise03':w=w+torch.as_tensor(rng.normal(0,.3,w.shape).astype('float32'),device=device)
        m=valid.clone();m[:,:,free:]=False;v=torch.where(m,w,0.);rows=torch.arange(len(w),device=device)
        used=torch.zeros(len(w),len(paid),device=device,dtype=torch.bool);actions=[];spent=torch.zeros(len(w),device=device,dtype=torch.long)
        with torch.no_grad():
            for j in range(min(budget,len(paid))):
                if policy=='fixed':score=-torch.arange(len(paid),device=device)[None].expand(len(w),-1).float()
                elif policy=='random':score=torch.as_tensor(prng.random((len(w),len(paid))).astype('float32'),device=device)
                else:score=c.pick(model,v,m,paid,policy,prng)
                k=score.masked_fill(used,-torch.inf).argmax(1);a=torch.as_tensor(paid,device=device)[k]
                ok=valid[rows,-1,a];v[rows,-1,a]=torch.where(ok,w[rows,-1,a],0.);m[rows,-1,a]=ok;used[rows,k]=True;spent+=1;actions.append(a.cpu().numpy())
            ps.append(model(v,m)[0].softmax(-1).cpu().numpy())
        costs.append(spent.cpu().numpy());acts.append(np.stack(actions,1) if actions else np.empty((len(w),0),int))
    p=np.concatenate(ps);cost=np.concatenate(costs);y=ds['y'];g=ds['group'];z=p.argmax(1);ok=z==y
    from sklearn.metrics import f1_score
    return {'accuracy':float(ok.mean()),'macro_f1':float(f1_score(y,z,labels=np.arange(len(ds['classes'])),average='macro',zero_division=0)),'mean_cost':float(cost.mean()),'n_windows':len(y),'n_groups':len(np.unique(g)),'group_accuracy':{str(k):float(ok[g==k].mean()) for k in np.unique(g)}},dict(prob=p,y=y,group=np.asarray(g,dtype=str),cost=cost,actions=np.concatenate(acts))
def hydraulic(path):
    # Public UCI dataset: 2,205 measured 60-second test-rig cycles.
    # 14 physical channels; exclude virtual CE/CP/SE to avoid indirect label proxies.
    channels=[f'PS{i}' for i in range(1,7)]+['EPS1','FS1','FS2']+[f'TS{i}' for i in range(1,5)]+['VS1']
    with zipfile.ZipFile(path) as outer:
        z=outer
        if not any(Path(n).name.lower()=='profile.txt' for n in z.namelist()):
            nested=[n for n in z.namelist() if n.lower().endswith('.zip')]
            if len(nested)!=1:raise ValueError('unexpected hydraulic archive layout')
            z=zipfile.ZipFile(io.BytesIO(z.read(nested[0])))
        names={Path(n).name.lower():n for n in z.namelist()}
        def read(n):
            with z.open(names[n.lower()]) as f:return np.loadtxt(f,dtype=np.float32)
        profile=read('profile.txt')
        if profile.shape!=(2205,5):raise ValueError('profile shape')
        arr=[]
        for name in channels:
            a=read(name+'.txt')
            if a.shape[0]!=2205 or a.shape[1]%60 or not np.isfinite(a).all():raise ValueError('bad sensor '+name)
            arr.append(a.reshape(2205,60,-1).mean(2))
        if z is not outer:z.close()
    X=np.stack(arr,-1);group=np.cumsum(np.r_[True,np.any(profile[1:,:4]!=profile[:-1,:4],axis=1)])
    # Hold out complete contiguous condition blocks; deterministic split with train label coverage.
    groups=np.unique(group);rng=np.random.default_rng(20261214)
    for attempt in range(100):
        perm=rng.permutation(groups);test=np.isin(group,perm[:max(1,len(groups)//4)]);train=~test
        if all(set(profile[train,k])==set(profile[:,k]) and set(profile[test,k])==set(profile[:,k]) for k in range(4)):break
    else:raise ValueError('could not split condition blocks with class coverage')
    result=[]
    for col,target in enumerate(['cooler','valve','pump','accumulator']):
        classes,labels=np.unique(profile[:,col],return_inverse=True)
        def make(sel):
            # One end-of-cycle raw 60-bin sequence per cycle. No future observations.
            return dict(x=X[sel],y=labels[sel],group=group[sel],classes=[str(v) for v in classes],channels=channels,free=8,signature=None)
        result.append(('hydraulic_'+target,make(train),make(test)))
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--v3',type=Path,required=True);ap.add_argument('--hydraulic',type=Path,default=Path('/root/micore_v5_hydraulic.zip'));ap.add_argument('--hours',type=float,default=6);ap.add_argument('--epochs',type=int,default=15);ap.add_argument('--physical-epochs',type=int,default=30);a=ap.parse_args()
    if a.hours<=.05 or min(a.epochs,a.physical_epochs)<1:ap.error('invalid compute budget')
    start=time.monotonic();deadline=start+a.hours*3600-45;device=c.devcheck();check_prepared(a.repo,a.prepared)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    run=json.loads((a.v3/'run.json').read_text())
    if run['order']!=v3.ORDER.tolist() or run['fit']!=dense.FIT or run['gate']!=dense.GATE or run['dev']!=dense.DEV or run['prepared_sha']!=sha(a.prepared):raise ValueError('V3 provenance mismatch')
    if run['scripts'].get('v3_1.py')!=sha(Path(v3.__file__)):raise ValueError('V3 implementation mismatch')
    variants=[(f,k,s) for f in FREE for k in (['tcn','transformer'] if f in [8,16] else ['tcn']) for s in SEEDS]
    sources={}
    for f,k,s in variants:
        d=a.v3/f'f{f}_{k}_{s}_train';m=json.loads((d/'COMPLETE.json').read_text())
        h=sha(d/'model.pt')
        if h!=m['model.pt']:raise ValueError('source checkpoint mismatch '+str(d))
        sources[d.name]=h
    cfg=dict(version='5.0',seeds=SEEDS,variants=variants,epochs=a.epochs,physical_epochs=a.physical_epochs,fit=dense.FIT,gate=dense.GATE,dev=dense.DEV,reserved=[351,500],prepared_sha=sha(a.prepared),v3_scaler_sha=sha(a.v3/'scaler.npz'),sources=sources,torch=str(torch.__version__),hip=str(torch.version.hip),gpu=torch.cuda.get_device_name(0),batch=int(os.getenv('MICORE_V5_EP_BATCH','16')),scripts={Path(q.__file__).name:sha(Path(q.__file__)) for q in [v3,c,dense,data]},runner_sha=sha(Path(__file__)),scientific_status='exploratory_only')
    cfg=json.loads(json.dumps(cfg))
    if (out/'run.json').exists():
        if json.loads((out/'run.json').read_text())!=cfg:raise ValueError('resume config mismatch')
    else:atomic(out/'run.json',cfg)
    ledger=json.loads((out/'ledger.json').read_text()) if (out/'ledger.json').exists() else []
    done={j['task'] for j in ledger if j['status']=='complete'}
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
    status='failed'
    try:
        print('LOAD VERIFIED TEP RAW WINDOWS',flush=True)
        tr=dense.load(a.repo,'training',dense.FIT,True);raw,y=reconstruct(tr);del tr
        scale=np.load(a.v3/'scaler.npz');mu,sd=scale['mean'],scale['std']
        if not np.array_equal(scale['order'],v3.ORDER):raise ValueError('scaler order')
        raw=c.norm(raw[:,:,v3.ORDER],mu,sd)
        ga=dense.load(a.repo,'training',dense.GATE);dv=dense.load(a.repo,'testing',dense.DEV)
        gate=(c.norm(ga['x'][:,:,v3.ORDER],mu,sd),ga['y'],ga['group'])
        dev=(c.norm(dv['x'][:,:,v3.ORDER],mu,sd),dv['y'],dv['group'])
        long=load_dev_long(a.repo);long=(c.norm(long[0][:,:,v3.ORDER],mu,sd),long[1],long[2])
        if not all(np.isfinite(x).all() for x in [raw,gate[0],dev[0],long[0]]):raise ValueError('nonfinite TEP')
        atomic(out/'data_counts.json',dict(fit_episodes=len(raw),fit_raw_rows=int(raw.shape[0]*raw.shape[1]),fit_windows=int(y.size),gate_episodes=len(gate[0]),dev_episodes=len(dev[0]),dev_checkpoints=49,long_checkpoints=(long[0].shape[1]-W)//5+1,channels=52,physical_status='see physical_inventory.json'))
        def model_for(f,k,s,variant):
            m=Hybrid(k,'base' if variant=='base' else 'memory').to(device)
            if variant!='full':
                src=a.v3/f'f{f}_{k}_{s}_train/model.pt';m.base.load_state_dict(torch.load(src,map_location=device,weights_only=True)['model'])
            if variant=='base':return m.eval()
            if variant=='robust':
                prev=model_for(f,k,s,'memory');m.load_state_dict(prev.state_dict());del prev
            name=f'{variant}_f{f}_{k}_s{s}_train'
            p=task(name,lambda p:train_hybrid(m,raw,y,f,variant,s,a.epochs,device,deadline,p))
            m.load_state_dict(torch.load(p/'model.pt',map_location=device,weights_only=True)['model']);return m.eval()
        def ev(m,f,k,s,var,b,pol,when='uniform',sub=0,stress='clean',split='dev'):
            name=f'{var}_f{f}_{k}_s{s}_{split}_u{sub}_{pol}_b{b}_{when}_{stress}'
            def work(p):
                arr,labels,g={'dev':dev,'gate':gate,'long':long}[split]
                metrics,trace=evaluate(m,arr,labels,g,f,sub,b,pol,when,stress,s,device,deadline)
                metrics.update(variant=var,free=f,kind=k,seed=s,split=split,subset=sub,policy=pol,budget=b,schedule=when,stress=stress)
                atomic(p/'metrics.json',metrics);np.savez_compressed(p/'trace.npz',**trace)
            return task(name,work)
        # Core paired architecture/seed comparisons first. No selection on development scores.
        for f,k,s in variants:
            for var in ['base','memory','robust']:
                m=model_for(f,k,s,var)
                for b,pol,when in [(0,'fixed','uniform'),(5,'entropy','uniform'),(5,'fixed','uniform'),(5,'random','uniform'),(5,'decision','uniform'),(5,'entropy','early')]:
                    ev(m,f,k,s,var,b,pol,when)
                for stress in ['noise03','drop30','outage30','drift']:
                    ev(m,f,k,s,var,0,'fixed',stress=stress)
                    if f in [8,16]:ev(m,f,k,s,var,5,'entropy',stress=stress)
                if var in ['memory','robust'] and f in [8,16]:
                    gp=ev(m,f,k,s,var,5,'entropy',split='gate')
                    dp=ev(m,f,k,s,var,5,'entropy')
                    gm=json.loads((gp/'metrics.json').read_text());dm=json.loads((dp/'metrics.json').read_text())
                    def select(p):
                        d=gm['detection_thresholds'];th=max(d,key=lambda k: d[k]['fault_sensitivity']-d[k]['nominal_false_alarm'])
                        rr=gm['revision'];baseline=rr['0.0_1']
                        opts=[(v['harmful'],-v['mean_accuracy'],k) for k,v in rr.items() if v['mean_accuracy']>=baseline['mean_accuracy']-.01]
                        rule=min(opts)[2]
                        atomic(p/'selection.json',{'threshold':th,'criterion':'gate sensitivity minus nominal false alarm; revision harm within 1pp trajectory tolerance','gate_detector':d[th],'dev_detector':dm['detection_thresholds'][th],'revision_rule':rule,'gate_revision':rr[rule],'dev_revision':dm['revision'][rule],'dev_unrestricted':dm['revision']['0.0_1'],'certificate':False})
                    task(f'{var}_f{f}_{k}_s{s}_gate_selection',select)
                del m;torch.cuda.empty_cache()
        # Independently trained raw full-information reference.
        for s in SEEDS:
            m=model_for(52,'tcn',s,'full');ev(m,52,'tcn',s,'full',0,'fixed');del m
        # Physical measured benchmarks before expensive planning sweep.
        inventory={};sets=[]
        for name in ['chambers','liuice']:
            try:
                tt,vv=data.physical(a.repo,name);sets.append((name,tt,vv))
            except Exception as exc:inventory[name]={'status':'adapter_failed','error':repr(exc)}
        if (out/'hydraulic_source.json').exists():
            if not a.hydraulic.is_file() or sha(a.hydraulic)!=json.loads((out/'hydraulic_source.json').read_text())['sha256']:raise ValueError('hydraulic source missing or changed on resume')
        if a.hydraulic.is_file():
            try:
                digest=sha(a.hydraulic);manifest=out/'hydraulic_source.json'
                if manifest.exists() and json.loads(manifest.read_text())['sha256']!=digest:raise ValueError('hydraulic source changed since first use')
                sets+=hydraulic(a.hydraulic);inventory['hydraulic_source']={'sha256':digest,'url':'https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems'}
                atomic(manifest,inventory['hydraulic_source'])
            except Exception as exc:inventory['hydraulic']={'status':'adapter_failed','error':repr(exc)}
        else:inventory['hydraulic']={'status':'not_staged'}
        atomic(out/'physical_inventory.json',inventory)
        for name,tt,vv in sets:
            if not np.isfinite(tt['x']).all() or not np.isfinite(vv['x']).all():raise ValueError('nonfinite physical '+name)
            if set(tt['group'])&set(vv['group']):raise ValueError('physical group overlap '+name)
            D0=tt['x'].shape[-1];K0=len(tt['classes']);mm,ss=c.scale_fit(tt['x']);xx=c.norm(tt['x'],mm,ss);zz=c.norm(vv['x'],mm,ss)
            inventory[name]=dict(status='running',fit_windows=len(xx),dev_windows=len(zz),fit_groups=len(np.unique(tt['group'])),dev_groups=len(np.unique(vv['group'])),channels=tt['channels'],classes=tt['classes'],note='reused exploratory physical split' if name in ['chambers','liuice'] else 'new blocked condition-cycle split; exploratory')
            atomic(out/'physical_inventory.json',inventory)
            np.savez(out/f'{name}_scaler.npz',mean=mm,std=ss)
            atomic(out/f'{name}_split.json',{'fit_groups':[str(g) for g in np.unique(tt['group'])],'dev_groups':[str(g) for g in np.unique(vv['group'])]})
            graphs={'tcn':None}
            if name=='chambers':
                sig=tt['signature'];A=((sig.T@sig)>0).astype(np.float32);np.fill_diagonal(A,1);perm=np.random.default_rng(17).permutation(D0)
                graphs.update(physical_projection=A,shuffled_projection=A[perm][:,perm],self_only=np.eye(D0,dtype=np.float32))
                atomic(out/'chambers_graphs.json',{k:v.tolist() for k,v in graphs.items() if v is not None})
            for free in sorted({max(2,D0//3),max(3,D0//2),D0}):
                for seed in SEEDS:
                    for kind,adj in graphs.items():
                        if kind!='tcn' and free!=max(3,D0//2):continue
                        prefix=f'{name}_f{free}_{kind}_s{seed}';arch='tcn' if adj is None else 'graph'
                        tp=task(prefix+'_train',lambda p:c.fit(xx,tt['y'],K0,free,arch,device,deadline,a.physical_epochs,seed,p,adj))
                        model=c.Model(D0,K0,arch,adj=adj).to(device);model.load_state_dict(torch.load(tp/'model.pt',map_location=device,weights_only=True)['model']);model.eval()
                        grid=[(0,'fixed','clean'),(0,'fixed','noise03'),(0,'fixed','drop30')]
                        if free<D0:grid += [(b,pol,'clean') for b in [1,2] for pol in ['fixed','random','entropy','decision'] if b<=D0-free]
                        for b,pol,stress in grid:
                            def work(p):
                                m,t=physical_report(model,vv,zz,free,b,pol,seed,device,deadline,stress)
                                m.update(dataset=name,free=free,kind=kind,seed=seed,budget=b,policy=pol,stress=stress);atomic(p/'metrics.json',m);np.savez_compressed(p/'trace.npz',**t)
                            task(prefix+f'_{pol}_b{b}_{stress}',work)
                        del model
            inventory[name]['status']='complete';atomic(out/'physical_inventory.json',inventory)
        # Planning and longer-horizon trials: true two-query same-checkpoint planning, matched schedules.
        for f,k,s in variants:
            if f not in [8,16]:continue
            m=model_for(f,k,s,'robust')
            for sub in range(3):
                for b in [4,10]:
                    for pol in ['fixed','random','entropy','decision','twoquery']:
                        ev(m,f,k,s,'robust',b,pol,'pair',sub)
                for pol in ['entropy','twoquery']:
                    ev(m,f,k,s,'robust',4,pol,'pair',sub,split='long')
            del m;torch.cuda.empty_cache()
        status='finished_scheduled_jobs'
    except c.Deadline:status='time_budget_reached'
    except Exception:(out/'fatal.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        paired={};reports={}
        for path in out.glob('*/metrics.json'):
            m=json.loads(path.read_text())
            if 'groups' in m:reports[path.parent.name]=m
        for name,m in reports.items():
            if m.get('policy') not in ['decision','twoquery']:continue
            base=reports.get(name.replace('_'+m['policy']+'_','_entropy_'))
            if not base or abs(m['final_cost']-base['final_cost'])>1e-6 or set(m['groups'])!=set(base['groups']):continue
            keys=sorted(m['groups']);vals={}
            for metric in ['final','trajectory','early']:
                delta=np.array([m['groups'][g][metric]-base['groups'][g][metric] for g in keys]);rng=np.random.default_rng(2026);boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
                vals[metric]={'delta_pp':float(delta.mean()*100),'descriptive_group_bootstrap_95_pp':(np.quantile(boot,[.025,.975])*100).tolist(),'groups':len(keys)}
            paired[name]=vals
        atomic(out/'paired_exploratory.json',paired)
        atomic(out/'summary.json',dict(status=status,seconds_this_invocation=time.monotonic()-start,completed=len(done),failed_attempts=sum(j['status']=='failed' for j in ledger),incomplete_attempts=sum(j['status']=='incomplete' for j in ledger),scientific_status='exploratory_only'))
    if status=='failed':raise SystemExit(1)
    if status=='time_budget_reached':raise SystemExit(124)
if __name__=='__main__':main()
