"""MICoRe-FUSE V4: exploratory TEP checkpoint-level causal replay."""
import argparse, json, os, time, traceback, platform, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import campaign as c
import dense_v2 as dense
from prepare import atomic, sha, check_prepared
D=52; K=21; SEEDS=[11,23,47]; FREE=[8,16,24,33]
# Original 33 continuously available variables; 19 other variables remain paid.
SUBSETS=np.stack([np.random.default_rng(s).permutation(33) for s in [20261214,704,1907]])
MASKS=np.stack([np.isin(np.arange(D),order[:f]) for order in SUBSETS for f in FREE])
EARLY=slice(1,9)
def features(cur,avg,mask,amask,free,last,age):
    return torch.cat([torch.where(mask,cur,0.),torch.where(amask,avg,0.),mask.float(),amask.float(),free.float(),last,age],-1)
class Net(nn.Module):
    def __init__(self,variant,width=96):
        super().__init__();self.variant=variant;self.width=width
        self.inp=nn.Sequential(nn.Linear(7*D,width),nn.LayerNorm(width),nn.GELU())
        self.gru=nn.GRU(width,width,batch_first=True);self.cls=nn.Linear(width,K)
        self.det=nn.Linear(width,1);self.now=nn.Linear(width,2*D);self.future=nn.Linear(width,4*D)
    def heads(self,h):
        mu,ls=self.now(h).chunk(2,-1);fm,fl=self.future(h).chunk(2,-1)
        return self.cls(h),self.det(h).squeeze(-1),mu,ls.clamp(-3,2),fm,fl.clamp(-3,2)
    def forward(self,z):
        v=self.inp(z)
        if self.variant=='local':
            shape=v.shape;h=self.gru(v.reshape(-1,1,self.width))[0].reshape(shape)
        else:h=self.gru(v)[0]
        return self.heads(h)
    def step(self,z,h):
        v=self.inp(z)[:,None];a,hn=self.gru(v,None if self.variant=='local' else h[None])
        return self.heads(a[:,0]),hn[0]
def probs(o,hier=False):
    logits,det,*_=o
    if not hier:return logits.softmax(-1)
    q=det.sigmoid()[...,None];return torch.cat([1-q,q*logits[...,1:].softmax(-1)],-1)
def as_training(ds):
    n=len(dense.ENDS);x=ds['x']
    if len(x)%n:raise ValueError('window alignment')
    # Each complete episode is consecutive windows in dense.load's fixed loop.
    g=ds['group'].reshape(-1,n);y=ds['y'].reshape(-1,n)
    if not (g==g[:,:1]).all() or not (y[:,0]==0).all() or not (y[:,1:]==y[:,1:2]).all():raise ValueError('training layout mismatch')
    cur=np.ascontiguousarray(x[:,-1].reshape(-1,n,D));avg=x.mean(1).reshape(-1,n,D)
    return cur,avg,y,g[:,0]
def as_eval(x,ds):
    end=np.asarray(dense.OFF)+c.WINDOW
    cur=x[:,end-1];avg=np.stack([x[:,e-c.WINDOW:e].mean(1) for e in end],1)
    y=np.repeat(ds['y'][:,None],len(end),1);y[:,0]=0
    return cur,avg,y,ds['group']
def memory(cur,m,free,variant):
    # previous paid values only, not the current purchase; age capped at 48 checkpoints.
    if variant=='local':return torch.zeros_like(cur),torch.zeros_like(cur)
    t=torch.arange(cur.shape[1],device=cur.device)[None,:,None].expand_as(cur)
    ix=torch.where(m&~free,t,-1).cummax(1).values
    ix=torch.cat([torch.full_like(ix[:,:1],-1),ix[:,:-1]],1)
    return torch.where(ix>=0,cur.gather(1,ix.clamp_min(0)),0.),torch.where(ix>=0,(t-ix).clamp(max=48)/48.,1.)
def train_masks(cur,avg,variant,robust,mt):
    b,t,d=cur.shape;device=cur.device
    free=mt[torch.randint(len(mt),(b,),device=device)][:,None,:].expand_as(cur)
    if variant=='full':free=torch.ones_like(free)
    # Mixture: zero-paid, sparse budgets, dense current purchases, all-information.
    u=torch.rand(b,1,1,device=device)
    rate=torch.where(u<.30,0.,torch.where(u<.85,.008+torch.rand_like(u)*.12,torch.where(u<.95,.5,1.)))
    m=free|(torch.rand_like(cur)<rate);am=free.clone()
    if variant=='full':m=free.clone()
    m=m&torch.isfinite(cur);am=am&torch.isfinite(avg)
    xc=torch.nan_to_num(cur);xa=torch.nan_to_num(avg)
    if robust:
        stress=torch.rand(b,1,1,device=device)
        drop=(stress>=.55)&(stress<.8);noise=stress>=.8
        m=m&(~drop|(torch.rand_like(cur)>=.30));am=am&(~drop|(torch.rand_like(avg)>=.30))
        xc=xc+noise*torch.randn_like(xc)*.3;xa=xa+noise*torch.randn_like(xa)*.3
    last,age=memory(xc,m,free,variant)
    return features(xc,xa,m,am,free,last,age),m
def nll(mu,ls,target,mask):
    safe=torch.where(mask,target,mu.detach())
    return ((.5*(safe-mu).square()*torch.exp(-2*ls)+ls)*mask).sum()/mask.sum().clamp_min(1)
def train(train_data,variant,robust,seed,epochs,device,deadline,p):
    c.seed(seed);model=Net(variant).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    cur,avg,y=[torch.as_tensor(a,device=device) for a in train_data[:3]]
    mt=torch.as_tensor(MASKS,device=device);hist=[];batch=int(os.getenv('MICORE_V4_BATCH','64'))
    nominal=(y==0).sum();fault=(y!=0).sum()
    for ep in range(epochs):
        total=0.;count=0
        for ix in torch.randperm(len(cur),device=device).split(batch):
            c.check(deadline);x,a,b=cur[ix],avg[ix],y[ix];z,m=train_masks(x,a,variant,robust,mt)
            log,det,mu,ls,fm,fl=model(z)
            weight=torch.where(b==0,y.numel()/(2*nominal.clamp_min(1)),y.numel()/(2*fault.clamp_min(1)))
            loss=F.cross_entropy(log.flatten(0,1),b.flatten())+.25*(F.binary_cross_entropy_with_logits(det,(b!=0).float(),reduction='none')*weight).mean()
            hidden=(~m)&torch.isfinite(x)
            loss=loss+.15*nll(mu,ls,x,hidden)
            target=torch.cat([x[:,1:],a[:,1:]],-1);loss=loss+.10*nll(fm[:,:-1],fl[:,:-1],target,torch.isfinite(target))
            if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            total+=float(loss.detach())*len(ix);count+=len(ix)
        hist.append({'epoch':ep+1,'loss':total/count});atomic(p/'epochs.json',hist)
        torch.save({'model':model.state_dict(),'variant':variant,'epoch':ep+1},p/'model.tmp');(p/'model.tmp').replace(p/'model.pt')
    return model.eval()
def entropy(p):return -(p*p.clamp_min(1e-9).log()).sum(-1)
@torch.no_grad()
def scores(model,x,a,m,am,free,last,age,h,base,paid,policy,look=True):
    # Only hypothetical current measurements from predictive Gaussian; never actual hidden/future values.
    B=len(x);N=len(paid);dev=x.device
    ix=torch.arange(B,device=dev).repeat_interleave(N*3);ch=paid.repeat(B).repeat_interleave(3)
    q=torch.tensor([-math.sqrt(3),0.,math.sqrt(3)],device=dev).repeat(B*N)
    values=base[2][ix,ch]+base[3][ix,ch].exp()*q
    r=torch.arange(len(ix),device=dev);xx=x[ix].clone();mm=m[ix].clone();xx[r,ch]=values;mm[r,ch]=True
    o,hh=model.step(features(xx,a[ix],mm,am[ix],free[ix],last[ix],age[ix]),h[ix])
    pp=probs(o);weights=torch.tensor([1/6,2/3,1/6],device=dev)
    p0=probs(base);gain=entropy(p0)[:,None]-(entropy(pp).reshape(B,N,3)*weights).sum(-1)
    dec=(pp.max(-1).values.reshape(B,N,3)*weights).sum(-1)-p0.max(-1).values[:,None]
    if policy=='entropy':return gain
    if policy=='decision':return dec+.25*gain
    # Approximate one-query/two-checkpoint lookahead; future free observations are model means.
    # No second query is simulated, no future data is read. Compare against predicted no-query evolution.
    if not look:return dec+.25*gain
    def advance(o,hh,ff,ll,ag):
        fcur,favg=o[4].chunk(2,-1)
        nxt,_=model.step(features(fcur,favg,ff,ff,ff,ll,ag),hh)
        return probs(nxt).max(-1).values
    prior_paid=m&~free
    nl=torch.where(prior_paid,x,last);na=torch.where(prior_paid,torch.full_like(age,1/48),(age+1/48).clamp(max=1))
    ll=nl[ix].clone();ag=na[ix].clone()
    if model.variant!='local':ll[r,ch]=values;ag[r,ch]=1/48
    else:nl.zero_();na.zero_();ll.zero_();ag.zero_()
    no=advance(base,model.step(features(x,a,m,am,free,last,age),h)[1],free,nl,na)
    yes=advance(o,hh,free[ix],ll,ag)
    future=(yes.reshape(B,N,3)*weights).sum(-1)-no[:,None]
    return dec+.25*gain+.7*future
def quota(t,n,b,when):
    if t==0 or b==0:return 0
    span=min(8,n-1) if when=='early' else n-1
    if t>span:return 0
    return (b*t+span-1)//span-(b*(t-1)+span-1)//span if when=='early' else b*t//span-b*(t-1)//span
@torch.no_grad()
def replay(model,data,free_mask,budget,policy,when,seed,device,deadline,stress='clean',trigger=.80,threshold=.015,hier=False):
    cur,avg,y,g=data;B,T,D0=cur.shape
    # Fixed random streams shared across policies; perturb checkpoint summaries, not raw waveforms.
    rng=np.random.default_rng(seed+90210);prng=np.random.default_rng(seed+23)
    x=torch.as_tensor(cur,device=device);a=torch.as_tensor(avg,device=device)
    valid=torch.isfinite(x);av=torch.isfinite(a)
    if stress=='drop30':
        valid=valid&torch.as_tensor(rng.random(cur.shape)>=.30,device=device)
        av=av&torch.as_tensor(rng.random(avg.shape)>=.30,device=device)
    elif stress=='noise03':
        x=x+torch.as_tensor(rng.normal(0,.3,cur.shape).astype('float32'),device=device)
        a=a+torch.as_tensor(rng.normal(0,.3,avg.shape).astype('float32'),device=device)
    free=torch.as_tensor(free_mask,device=device)[None].expand(B,-1);paid=torch.where(~free[0])[0]
    h=torch.zeros(B,model.width,device=device);last=torch.zeros(B,D,device=device);age=torch.ones_like(last)
    spent=torch.zeros(B,dtype=torch.long,device=device);rows=torch.arange(B,device=device)
    probs_out=[];cost=[];actions=[];pred_error=[];pred_nll=[];cov=[]
    for t in range(T):
        c.check(deadline);m=free&valid[:,t];am=free&av[:,t]
        # Actual paid values are never provided before the choice; observation mask is free availability only.
        xx=torch.where(m,x[:,t],0.);aa=torch.where(am,a[:,t],0.)
        if model.variant=='local':last.zero_();age.zero_()
        base,_=model.step(features(xx,aa,m,am,free,last,age),h);used=torch.zeros(B,len(paid),dtype=torch.bool,device=device)
        q=quota(t,T,budget,when) if when in ['early','uniform'] else int(t>0 and budget>0)
        acts=np.full((B,q),-1,np.int16)
        for j in range(q):
            eligible=spent<budget
            if when=='trigger':eligible &= probs(base).max(-1).values<trigger
            if not eligible.any() or len(paid)==0:break
            if policy=='fixed':s=-((torch.arange(len(paid),device=device)[None]-spent[:,None])%len(paid)).float()
            elif policy=='random':s=torch.as_tensor(prng.random((B,len(paid))).astype('float32'),device=device)
            else:
                # Bound candidate memory; chunks preserve identical scores.
                s=torch.cat([scores(model,xx[i:i+48],aa[i:i+48],m[i:i+48],am[i:i+48],free[i:i+48],last[i:i+48],age[i:i+48],h[i:i+48],tuple(z[i:i+48] for z in base),paid,policy,t<T-1) for i in range(0,B,48)])
            s=s.masked_fill(used,-torch.inf);k=s.argmax(1)
            eligible &= torch.isfinite(s[rows,k])
            if when=='joint':eligible &= s[rows,k]>threshold
            ii=rows[eligible];ch=paid[k[eligible]]
            ok=valid[ii,t,ch];val=x[ii,t,ch]
            if ok.any():
                er=val[ok]-base[2][ii[ok],ch[ok]];ls=base[3][ii[ok],ch[ok]];z=er*torch.exp(-ls)
                pred_error.extend(er.abs().cpu().tolist());pred_nll.extend((.5*z.square()+ls+.5*math.log(2*math.pi)).cpu().tolist());cov.extend((z.abs()<=1.96).cpu().tolist())
            # Failed purchases count toward budget, no free availability oracle.
            xx[ii,ch]=torch.where(ok,val,0.);m[ii,ch]=ok;used[ii,k[eligible]]=True;spent[ii]+=1
            acts[eligible.cpu().numpy(),j]=ch.cpu().numpy()
            base,_=model.step(features(xx,aa,m,am,free,last,age),h)
        base,h=model.step(features(xx,aa,m,am,free,last,age),h)
        acquired=m&~free
        last=torch.where(acquired,xx,last);age=torch.where(acquired,torch.full_like(age,1/48),(age+1/48).clamp(max=1))
        probs_out.append(probs(base,hier).cpu().numpy());cost.append(spent.cpu().numpy().copy())
        actions.append(np.pad(acts,((0,0),(0,max(0,budget-q))),constant_values=-1)[:,:budget])
    p=np.stack(probs_out,1);cost=np.stack(cost,1);act=np.stack(actions,1)
    return dict(prob=p,cost=cost,actions=act,y=y,group=g),dict(query_mae=float(np.mean(pred_error)) if pred_error else None,query_nll=float(np.mean(pred_nll)) if pred_nll else None,query_95coverage=float(np.mean(cov)) if cov else None)
def metrics(trace,extra):
    p=trace['prob'];y=trace['y'];g=trace['group'];cost=trace['cost'];pred=p.argmax(-1);ok=pred==y
    from sklearn.metrics import f1_score
    m=dict(final_accuracy=float(ok[:,-1].mean()),mean_accuracy=float(ok.mean()),early_accuracy=float(ok[:,EARLY].mean()),final_macro_f1=float(f1_score(y[:,-1],pred[:,-1],labels=list(range(K)),average='macro',zero_division=0)),final_cost=float(cost[:,-1].mean()),accuracy_by_step=ok.mean(0).tolist(),mean_cost_by_step=cost.mean(0).tolist(),prefault_false_alarm=float((pred[:,0]!=0).mean()),nominal_false_alarm=float((pred[y[:,-1]==0]!=0).mean()) if (y[:,-1]==0).any() else None)
    faulty=y[:,-1]!=0;found=(pred[faulty,1:]==y[faulty,1:]);m['fault_isolated_fraction']=float(found.any(1).mean()) if len(found) else None
    m['isolation_delay_minutes_detected']=float((found[found.any(1)].argmax(1)+1).mean()*15) if found.any() else None
    m['groups']={str(i):dict(final=float(ok[g==i,-1].mean()),trajectory=float(ok[g==i].mean()),early=float(ok[g==i,EARLY].mean()),cost=float(cost[g==i,-1].mean())) for i in np.unique(g)}
    m['revision']={}
    for th in [0,.5,.7,.8,.9,.95]:
        for streak in [1,2,3] if th else [1]:
            old=pred[:,0].copy();run=np.ones(len(y),int);out=[old.copy()]
            for t in range(1,y.shape[1]):
                run=np.where(pred[:,t]==pred[:,t-1],run+1,1);old=np.where((p[:,t].max(-1)>=th)&(run>=streak),pred[:,t],old);out.append(old.copy())
            z=np.stack(out,1);harm=(z[:,:-1]==y[:,1:])&(z[:,1:]!=y[:,1:]);benef=(z[:,:-1]!=y[:,1:])&(z[:,1:]==y[:,1:])
            m['revision'][f'{th}_{streak}']=dict(final=float((z[:,-1]==y[:,-1]).mean()),trajectory=float((z==y).mean()),harmful=int(harm.sum()),beneficial=int(benef.sum()),groups_with_harm=int(len(np.unique(g[harm.any(1)]))))
    return m|extra
def evaluate(model,data,free,budget,policy,when,seed,device,deadline,stress='clean',hier=False,threshold=.015):
    trace,extra=replay(model,data,free,budget,policy,when,seed,device,deadline,stress,threshold=threshold,hier=hier)
    assert trace['cost'].max()<=budget and (np.diff(trace['cost'],axis=1)>=0).all()
    if when in ['early','uniform'] and budget:assert (trace['cost'][:,-1]==budget).all()
    assert (trace['actions']>=0).sum((1,2)).tolist()==trace['cost'][:,-1].tolist()
    return metrics(trace,extra),trace

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--hours',type=float,default=5.5);ap.add_argument('--epochs',type=int,default=20);a=ap.parse_args()
    if not .05<=a.hours<=10 or a.epochs<1:ap.error('invalid budget')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic();deadline=start+a.hours*3600-45
    device=c.devcheck();check_prepared(a.repo,a.prepared)
    config={'version':'4.0','epochs':a.epochs,'seed':SEEDS,'subsets':SUBSETS.tolist(),'free':FREE,'fit':dense.FIT,'gate':dense.GATE,'dev':dense.DEV,'reserved':[351,500],'torch':str(torch.__version__),'hip':str(torch.version.hip),'gpu':torch.cuda.get_device_name(0),'python':platform.python_version(),'batch':int(os.getenv('MICORE_V4_BATCH','64')),'prepared_sha':sha(a.prepared),'scripts':{p.name:sha(p) for p in [Path(__file__),Path(c.__file__),Path(dense.__file__),Path(dense.d.__file__),Path(__file__).with_name('prepare.py')]},'scientific_status':'exploratory_only','checkpoint_minutes':15,'acquisition_unit':'one current scalar; failed attempts charged; free rolling mean excludes paid history'}
    if (out/'run.json').exists():
        if json.loads((out/'run.json').read_text())!=config:raise RuntimeError('resume configuration mismatch')
    else:atomic(out/'run.json',config)
    ledger=json.loads((out/'ledger.json').read_text()) if (out/'ledger.json').exists() else []
    done={j['task'] for j in ledger if j['status']=='complete'}
    def task(name,fn):
        c.check(deadline);p=out/name;p.mkdir(exist_ok=True)
        if name in done:
            mark=json.loads((p/'COMPLETE.json').read_text())
            if not mark or any(not (p/k).is_file() or sha(p/k)!=v for k,v in mark.items()):raise RuntimeError('resume integrity '+name)
            return p
        t=time.monotonic();atomic(out/'active_task.json',{'task':name,'status':'running'});print('START',name,flush=True)
        (p/'error.txt').unlink(missing_ok=True)
        try:
            fn(p);files={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name not in ['COMPLETE.json','error.txt','model.tmp']}
            if not files:raise RuntimeError('empty evidence')
            atomic(p/'COMPLETE.json',files);status='complete';msg=None;done.add(name)
        except c.Deadline:status='incomplete';msg='deadline'
        except Exception as exc:status='failed';msg=str(exc);(p/'error.txt').write_text(traceback.format_exc())
        rec=dict(task=name,status=status,seconds=time.monotonic()-t,message=msg);ledger.append(rec);atomic(out/'ledger.json',ledger);atomic(out/'active_task.json',rec);print(name,status,msg,flush=True)
        if status=='incomplete':raise c.Deadline(msg)
        if status=='failed':raise RuntimeError(name+': '+msg)
        return p
    status='failed';(out/'fatal.txt').unlink(missing_ok=True)
    try:
        print('LOAD REAL TEP DATA',flush=True)
        tr=dense.load(a.repo,'training',dense.FIT,True);ga=dense.load(a.repo,'training',dense.GATE);dv=dense.load(a.repo,'testing',dense.DEV)
        mu,sd=dense.scaler(tr['x']);tr['x']-=mu;tr['x']/=sd
        td=as_training(tr);del tr
        gd=as_eval(c.norm(ga.pop('x'),mu,sd),ga);dd=as_eval(c.norm(dv.pop('x'),mu,sd),dv)
        np.savez(out/'scaler.npz',mean=mu,std=sd)
        atomic(out/'data_counts.json',{'fit_episodes':len(td[0]),'fit_windows':int(td[2].size),'gate_episodes':len(gd[0]),'dev_episodes':len(dd[0]),'checkpoints':dd[2].shape[1],'channels':D})
        def model_for(variant,robust,seed):
            name=f'{variant}_r{int(robust)}_s{seed}_train'
            p=task(name,lambda p:train(td,variant,robust,seed,a.epochs,device,deadline,p))
            net=Net(variant).to(device);net.load_state_dict(torch.load(p/'model.pt',map_location=device,weights_only=True)['model']);return net.eval()
        def ev(net,variant,robust,seed,free,sub,budget,policy,when,stress='clean',hier=False,split='dev',threshold=.015):
            name=f'{variant}_r{int(robust)}_s{seed}_{split}_f{free}_u{sub}_{policy}_b{budget}_{when}_h{int(hier)}_{stress}'
            if when=='joint':name+=f'_th{threshold:g}'
            mask=np.ones(D,dtype=bool) if free==52 else np.isin(np.arange(D),SUBSETS[sub,:free])
            def work(p):
                m,t=evaluate(net,gd if split=='gate' else dd,mask,budget,policy,when,seed,device,deadline,stress,hier,threshold)
                m.update(variant=variant,robust=robust,seed=seed,free=free,subset=sub,policy=policy,budget=budget,schedule=when,stress=stress,hierarchical=hier,split=split,joint_threshold=threshold if when=='joint' else None)
                np.savez_compressed(p/'trace.npz',**t);atomic(p/'metrics.json',m)
            p=task(name,work);return json.loads((p/'metrics.json').read_text())
        variants=[('local',True),('memory',True),('memory',False),('full',False)]
        # Core coverage across all seeds BEFORE larger grids. Full-information independently trained.
        for seed in SEEDS:
            for variant,robust in variants:
                net=model_for(variant,robust,seed)
                if variant=='full':
                    ev(net,variant,robust,seed,52,0,0,'fixed','uniform')
                    del net;continue
                for free in FREE:
                    for pol in ['fixed','random','entropy','decision','lookahead']:
                        ev(net,variant,robust,seed,free,0,5,pol,'uniform')
                    ev(net,variant,robust,seed,free,0,0,'fixed','uniform')
                    for pol in ['entropy','lookahead']:
                        ev(net,variant,robust,seed,free,0,5,pol,'early')
                    ev(net,variant,robust,seed,free,0,0,'fixed','uniform',hier=True)
                del net;torch.cuda.empty_cache()
        # Fixed predeclared subset sensitivity and corruption ablations, not selected on dev.
        for seed in SEEDS:
            for variant,robust in variants[:3]:
                net=model_for(variant,robust,seed)
                for free in [8,16]:
                    for sub in [1,2]:
                        ev(net,variant,robust,seed,free,sub,0,'fixed','uniform')
                        for pol in ['fixed','random','entropy','lookahead']:
                            ev(net,variant,robust,seed,free,sub,5,pol,'uniform')
                    for stress in ['drop30','noise03']:
                        for hier in [False,True]:
                            ev(net,variant,robust,seed,free,0,0,'fixed','uniform',stress,hier)
                        for pol in ['entropy','lookahead']:
                            ev(net,variant,robust,seed,free,0,5,pol,'uniform',stress)
                del net;torch.cuda.empty_cache()
        # Gate-only decision: expand costly horizon/budget sweeps only if memory/early acquisition
        # has useful gate headroom. Always retain both restricted configurations at budget five.
        for seed in SEEDS:
            net=model_for('memory',True,seed)
            for free in [8,16]:
                z=ev(net,'memory',True,seed,free,0,0,'fixed','uniform',split='gate')
                en=ev(net,'memory',True,seed,free,0,5,'entropy','uniform',split='gate')
                lk=ev(net,'memory',True,seed,free,0,5,'lookahead','uniform',split='gate')
                for th in [0.,.015,.05]:
                    ev(net,'memory',True,seed,free,0,5,'lookahead','joint',split='gate',threshold=th)
                gate_rows=[]
                for th in [0.,.015,.05]:
                    m=ev(net,'memory',True,seed,free,0,5,'lookahead','joint',split='gate',threshold=th)
                    gate_rows.append((m['mean_accuracy']-.002*m['final_cost'],th))
                th=max(gate_rows)[1]
                atomic(out/f'gate_choice_s{seed}_f{free}.json',{'threshold':th,'criterion':'gate mean accuracy minus .002 per query','gate_objectives':gate_rows,'expanded':max(en['mean_accuracy'],lk['mean_accuracy'])-z['mean_accuracy']>=.003})
                ev(net,'memory',True,seed,free,0,5,'lookahead','joint',threshold=th)
                ev(net,'memory',True,seed,free,0,5,'entropy','trigger')
                # Choose revision rule on gate only, under a fixed one-pp trajectory accuracy tolerance.
                rev=lk['revision'];baseline=rev['0_1']
                eligible=[(v['harmful'],-v['trajectory'],k) for k,v in rev.items() if v['trajectory']>=baseline['trajectory']-.01]
                chosen=min(eligible)[2]
                dm=ev(net,'memory',True,seed,free,0,5,'lookahead','uniform')
                atomic(out/f'revision_gate_s{seed}_f{free}.json',{'selected_rule':chosen,'criterion':'minimum gate harmful revisions within 1pp gate trajectory accuracy of unrestricted; tie higher accuracy','gate':rev[chosen],'dev_selected':dm['revision'][chosen],'dev_unrestricted':dm['revision']['0_1'],'certificate':False})
                if max(en['mean_accuracy'],lk['mean_accuracy'])-z['mean_accuracy']>=.003:
                    for budget in [1,3,10,19]:
                        for pol in ['fixed','random','entropy','lookahead']:
                            ev(net,'memory',True,seed,free,0,budget,pol,'uniform')
            del net;torch.cuda.empty_cache()
        status='finished_scheduled_jobs'
    except c.Deadline:status='time_budget_reached'
    except Exception:(out/'fatal.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        # Descriptive paired group deltas, same model/seed/subset/schedule/cost.
        reports={}
        for p in out.glob('*/metrics.json'):
            m=json.loads(p.read_text());reports[p.parent.name]=m
        paired={};rng=np.random.default_rng(21)
        for name,m in reports.items():
            if m['policy']!='lookahead' or m['schedule']!='uniform':continue
            base=reports.get(name.replace('_lookahead_','_entropy_'))
            if not base or set(m['groups'])!=set(base['groups']) or abs(m['final_cost']-base['final_cost'])>1e-6:continue
            vals={}
            for metric in ['final','trajectory','early']:
                delta=np.array([m['groups'][g][metric]-base['groups'][g][metric] for g in sorted(m['groups'])])
                boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
                vals[metric]={'delta_pp':float(100*delta.mean()),'descriptive_bootstrap_95_pp':(100*np.quantile(boot,[.025,.975])).tolist(),'numeric_groups':len(delta)}
            paired[name]=vals
        atomic(out/'paired_exploratory.json',paired);atomic(out/'summary.json',{'status':status,'seconds_this_invocation':time.monotonic()-start,'completed':len(done),'failed_attempts':sum(j['status']=='failed' for j in ledger),'incomplete_attempts':sum(j['status']=='incomplete' for j in ledger),'scientific_status':'exploratory_only'})
    if status=='failed':raise SystemExit(1)
    if status=='time_budget_reached':raise SystemExit(124)
if __name__=='__main__':main()
