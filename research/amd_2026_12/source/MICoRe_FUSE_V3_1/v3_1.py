"""V3 exploratory, decision-driven TEP study. Requires FAST + Dense V2 modules."""
import argparse, json, os, time, math, traceback, hashlib, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import campaign as c
import dense_v2 as dense
from prepare import atomic, sha, check_prepared
SEEDS=(11,23,47)
FREE=(8,16,24,33)
# Fixed nested prefix of a seeded permutation of the original 33 free channels.
ORDER=np.r_[np.random.default_rng(20261214).permutation(33),np.arange(33,52)]
EARLY=np.arange(1,9) # 15..120 min; step zero nominal
class Net(c.Model):
    def __init__(self,kind,width=96):
        if kind!='transformer':
            super().__init__(52,21,kind,width)
        else:
            nn.Module.__init__(self);self.kind=kind
            self.inp=nn.Linear(104,width);self.pos=nn.Parameter(torch.zeros(1,20,width))
            self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout=.1,batch_first=True,norm_first=True),2)
            self.cls=nn.Linear(width,21);self.pred=nn.Linear(width,104)
        self.detect=nn.Linear(width,1)
    def forward(self,x,m):
        _,_,z=self.encode_input(x,m)
        if self.kind=='gru':h=self.enc(z)[0][:,-1]
        elif self.kind=='tcn':h=self.enc(z.transpose(1,2)).mean(-1)
        else:h=self.enc(self.inp(z)+self.pos[:,:z.shape[1]])[:,-1]
        logit=self.cls(h);mu,ls=self.pred(h).chunk(2,-1)
        return logit,mu,ls.clamp(-3,2),self.detect(h).squeeze(-1)
def probs(o,hier):
    logit,_,_,det=o
    if not hier:return logit.softmax(-1)
    q=det.sigmoid()[:,None]
    return torch.cat((1-q,q*logit[:,1:].softmax(-1)),1)
def mask(x,free):
    m=torch.rand_like(x)<(torch.rand((len(x),1,1),device=x.device)*.12)
    m[:,:,:free]=True
    u=torch.rand(len(x),device=x.device)
    m[u<.35,:,free:]=False
    m[u>.85,-1,free:]=True
    # Some realistic sparse historical snapshots, plus current acquired subset.
    return m&torch.isfinite(x)
def train(x,y,free,kind,seed,device,deadline,epochs,p):
    c.seed(seed);model=Net(kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    xt=torch.from_numpy(x).to(device);yt=torch.from_numpy(y).to(device)
    nominal=torch.where(yt==0)[0];fault=torch.where(yt!=0)[0];hist=[]
    batch=int(os.environ.get('MICORE_V3_BATCH','512'))
    for ep in range(epochs):
        total=0.;count=0
        # Balanced binary auxiliary training without discarding original multiclass samples:
        # inverse-frequency weighting of binary BCE, all windows used each epoch.
        for idx in torch.randperm(len(xt),device=device).split(batch):
            c.check(deadline);a=xt[idx];b=yt[idx];m=mask(a,free);o=model(a,m);logit,mu,ls,det=o
            h=~m[:,-1]&torch.isfinite(a[:,-1]);target=torch.where(h,a[:,-1],mu.detach())
            nll=.5*(target-mu).square()*torch.exp(-2*ls)+ls
            w=torch.where(b==0,len(yt)/(2*max(1,len(nominal))),len(yt)/(2*max(1,len(fault))))
            loss=F.cross_entropy(logit,b)+.35*(F.binary_cross_entropy_with_logits(det,(b!=0).float(),reduction='none')*w).mean()+.2*(nll*h).sum()/h.sum().clamp_min(1)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=float(loss.detach())*len(idx);count+=len(idx)
        hist.append({'epoch':ep+1,'loss':total/count});atomic(p/'epochs.json',hist)
        torch.save({'model':model.state_dict(),'epoch':ep+1,'kind':kind},p/'model.tmp');(p/'model.tmp').replace(p/'model.pt')
    return model.eval()
@torch.no_grad()
def candidates(model,v,m,paid,base,truth=None,labels=None,hier=False):
    """Actual observations ONLY for labeled nondeployable hindsight oracle."""
    b=len(v);n=len(paid);dev=v.device
    ix=torch.arange(b,device=dev).repeat_interleave(n)
    ch=torch.tensor(paid,device=dev).repeat(b)
    if truth is None:
        q=torch.tensor([-math.sqrt(3),0.,math.sqrt(3)],device=dev)
        ix=ix.repeat_interleave(3);ch=ch.repeat_interleave(3)
        vals=base[1][ix,ch]+base[2][ix,ch].exp()*q.repeat(b*n)
    else:vals=torch.nan_to_num(truth[ix,ch],nan=0.,posinf=0.,neginf=0.)
    chunks=[]
    for start in range(0,len(ix),2048):
        i=ix[start:start+2048];j=ch[start:start+2048];r=torch.arange(len(i),device=dev)
        a=v[i].clone();mm=m[i].clone();a[r,-1,j]=vals[start:start+2048];mm[r,-1,j]=True
        chunks.append(probs(model(a,mm),hier))
    p=torch.cat(chunks)
    if truth is not None:
        p=p.reshape(b,n,21)
        # Prefer correct labels, then larger true-label probability. Actual truth never enters deployable policies.
        score=(p.argmax(-1)==labels[:,None]).float()+.5*p.gather(-1,labels[:,None,None].expand(-1,n,1)).squeeze(-1)
        return score
    return p.reshape(b,n,3,21)
def schedule_quota(step,n,budget,when):
    span=min(8,n-1) if when=='early' else n-1
    if step==0 or step>span:return 0
    return ((budget*step+span-1)//span-(budget*(step-1)+span-1)//span) if when=="early" else budget*step//span-budget*(step-1)//span
@torch.no_grad()
def replay_batch(model,x,y,free,budget,policy,when,rng,deadline,device,hier=False,stress='clean',stress_rng=None):
    x=torch.from_numpy(x).to(device);y=torch.from_numpy(y).to(device)
    b,L,d=x.shape;paid=list(range(free,d));n=len(dense.OFF);v=torch.zeros_like(x);m=torch.zeros_like(x,dtype=torch.bool)
    available=torch.isfinite(x)
    if stress_rng is None: stress_rng=np.random.default_rng(0)
    if stress=='drop30':available &= torch.from_numpy(stress_rng.random(x.shape)>=.3).to(device)
    elif stress=='noise03':x=x+torch.from_numpy(stress_rng.normal(0,.3,x.shape).astype(np.float32)).to(device)
    v[:,:,:free]=torch.where(available[:,:,:free],x[:,:,:free],0.);m[:,:,:free]=available[:,:,:free]
    spent=torch.zeros(b,dtype=torch.long,device=device);p=[];before=[];cost=[];actions=[];errors=[];nll=[];coverage=[]
    rows=torch.arange(b,device=device);pa=torch.tensor(paid,device=device)
    for t,o in enumerate(dense.OFF):
        c.check(deadline);e=c.WINDOW-1+o;w=v[:,e-c.WINDOW+1:e+1];mm=m[:,e-c.WINDOW+1:e+1]
        base=model(w,mm);pr=probs(base,hier);before.append(pr.cpu().numpy())
        quota=schedule_quota(t,n,budget,when) if when!='trigger' else int(t>0)
        used=torch.zeros(b,len(paid),dtype=torch.bool,device=device);act=np.full((b,quota),-1,np.int16)
        for j in range(quota):
            eligible=spent<budget
            if when=='trigger':eligible &= pr.max(-1).values<.80
            if not eligible.any():break
            if policy=='fixed':score=-((torch.arange(len(paid),device=device)[None,:]-spent[:,None])%len(paid)).float()
            elif policy=='fixed_repeat':score=-torch.arange(len(paid),device=device).float()[None].expand(b,-1)
            elif policy=='random':score=torch.from_numpy(rng.random((b,len(paid))).astype(np.float32)).to(device)
            elif policy=='oracle':
                # Hindsight uses actual readings and labels; no deployment claim.
                score=candidates(model,w,mm,paid,base,x[:,e],y[:,t],hier)
            else:
                pp=candidates(model,w,mm,paid,base,hier=hier);weights=torch.tensor([1/6,2/3,1/6],device=device)
                gain=c.entropy(pr)[:,None]-(c.entropy(pp)*weights).sum(-1)
                score=gain if policy=='entropy' else (pp.max(-1).values*weights).sum(-1)-pr.max(-1).values[:,None]+.25*gain
            if policy=='oracle':score=score.masked_fill(~available[:,e,pa],-torch.inf)
            score=score.masked_fill(used,-torch.inf);k=score.argmax(1);a=pa[k];eligible &= torch.isfinite(score[rows,k])
            i=rows[eligible];aa=a[eligible];ok=available[i,e,aa];val=x[i,e,aa]
            if ok.any():
                z=(val[ok]-base[1][i[ok],aa[ok]])/base[2][i[ok],aa[ok]].exp()
                errors.extend((val[ok]-base[1][i[ok],aa[ok]]).abs().cpu().tolist());nll.extend((.5*z.square()+base[2][i[ok],aa[ok]]+.5*math.log(2*math.pi)).cpu().tolist());coverage.extend((z.abs()<=1.96).cpu().tolist())
            used[i,k[eligible]]=True;v[i,e,aa]=torch.where(ok,val,0.);m[i,e,aa]=ok;spent[i]+=1
            act[eligible.cpu().numpy(),j]=aa.cpu().numpy()
            base=model(w,mm);pr=probs(base,hier)
        p.append(pr.cpu().numpy());cost.append(spent.cpu().numpy().copy());actions.append(act)
    return np.stack(p,1),np.stack(before,1),np.stack(cost,1),actions,errors,nll,coverage
def stable(p,y,g,threshold,streak):
    z=p.argmax(-1);conf=p.max(-1);old=z[:,0].copy();run=np.ones(len(z),int);pred=[old.copy()]
    for t in range(1,z.shape[1]):
        run=np.where(z[:,t]==z[:,t-1],run+1,1)
        old=np.where((conf[:,t]>=threshold)&(run>=streak),z[:,t],old);pred.append(old.copy())
    pred=np.stack(pred,1);old=pred[:,:-1];new=pred[:,1:];truth=y[:,1:]
    h=(old==truth)&(new!=truth);b=(old!=truth)&(new==truth)
    return {'final_accuracy':float((pred[:,-1]==y[:,-1]).mean()),'mean_accuracy':float((pred==y).mean()),'early_accuracy':float((pred[:,EARLY]==y[:,EARLY]).mean()),'harmful':int(h.sum()),'beneficial':int(b.sum()),'groups_with_harm':len(np.unique(g[h.any(1)]))}
def evaluate(model,ds,x,free,budget,policy,when,seed,deadline,device,hier=False,stress='clean'):
    rng=np.random.default_rng(seed);stress_rng=np.random.default_rng(seed+100003);y=np.repeat(ds['y'][:,None],len(dense.OFF),1);y[:,0]=0
    ps=[];bs=[];cs=[];acts=[];err=[];nl=[];cov=[]
    for i in range(0,len(x),128):
        p,b,cost,ac,e,n,k=replay_batch(model,x[i:i+128],y[i:i+128],free,budget,policy,when,rng,deadline,device,hier,stress,stress_rng)
        ps.append(p);bs.append(b);cs.append(cost);acts.append(ac);err+=e;nl+=n;cov+=k
    p=np.concatenate(ps);b=np.concatenate(bs);cost=np.concatenate(cs);c.OFFSETS=dense.OFF
    m=c.metrics(p,b,cost,y,ds['group'],ds['classes']);ok=p.argmax(-1)==y
    m.update(early_accuracy=float(ok[:,EARLY].mean()),mean_accuracy=float(ok.mean()),final_accuracy=float(ok[:,-1].mean()),early_cost=float(cost[:,EARLY[-1]].mean()),final_cost=float(cost[:,-1].mean()),query_mae=float(np.mean(err)) if err else None,query_nll=float(np.mean(nl)) if nl else None,query_95coverage=float(np.mean(cov)) if cov else None,oracle_only=policy=='oracle',hierarchical=hier,stress=stress)
    m['early_cost_by_group']={str(g):float(cost[ds['group']==g][:,EARLY[-1]].mean()) for g in np.unique(ds['group'])}
    pred=p.argmax(-1)
    m['nominal_final_recall']=float((pred[y[:,-1]==0,-1]==0).mean()) if (y[:,-1]==0).any() else None
    m['nominal_false_alarm_trajectory']=float((pred[y[:,-1]==0]!=0).mean()) if (y[:,-1]==0).any() else None
    m['stability']={f'{th}_{k}':stable(p,y,ds['group'],th,k) for th in [.5,.7,.8,.9] for k in [1,2,3]}
    # Per-group accuracy supports paired descriptive comparisons, not window-wise tests.
    groups=np.unique(ds['group']);m['group_early_accuracy']={str(g):float(ok[ds['group']==g][:,EARLY].mean()) for g in groups}
    actions=np.concatenate([np.stack([np.pad(a,((0,0),(0,max(0,budget-a.shape[1]))),constant_values=-1)[:,:budget] for a in ac],axis=1) for ac in acts]) if budget else np.empty((len(y),len(dense.OFF),0),np.int16)
    return m,dict(prob=p,before=b,cost=cost,y=y,group=ds['group'],actions=actions)
@torch.no_grad()
def observability(model,x,ds,free,device,deadline):
    """Pointwise hindsight, independent windows: zero or one current query.
    Not a bound on multi-step policies. Uses labels ONLY for diagnostic scoring."""
    paid=list(range(free,52)); rows_out=[]; yy=[]
    for i in range(0,len(x),128):
        a=torch.from_numpy(x[i:i+128]).to(device)
        lab=torch.from_numpy(ds['y'][i:i+128]).to(device)
        vals=[]
        for t in EARLY:
            c.check(deadline)
            e=c.WINDOW-1+dense.OFF[t]
            w=a[:,e-c.WINDOW+1:e+1]; finite=torch.isfinite(w)
            m=finite.clone();m[:,:,free:]=False
            base=model(w,m)
            zero=probs(base,False).argmax(-1)==lab
            score=candidates(model,w,m,paid,base,w[:,-1],lab)
            avail=finite[:,-1,paid]
            correct=((score>=1.)&avail).any(1)
            current=m.clone();current[:,-1]=finite[:,-1]
            fullnow=probs(model(w,current),False).argmax(-1)==lab
            fullhist=probs(model(w,finite),False).argmax(-1)==lab
            vals.append(torch.stack((zero,zero|correct,fullnow,fullhist),-1).cpu().numpy())
        rows_out.append(np.stack(vals,1))
    arr=np.concatenate(rows_out)
    names=['zero','optional_one_query_hindsight','all_current','all_history']
    result={k:float(arr[:,:,j].mean()) for j,k in enumerate(names)}
    result['by_step']={k:arr[:,:,j].mean(0).tolist() for j,k in enumerate(names)}
    result['pointwise_headroom_pp']=100*(result[names[1]]-result['zero'])
    result['note']='Gate-set diagnostic only; independent early checkpoints, optional single current query with hindsight, no future readings; all-history is a different information regime.'
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--hours',type=float,default=3);ap.add_argument('--epochs',type=int,default=20);a=ap.parse_args()
    if a.hours<=0 or a.epochs<1:ap.error('positive hours and epochs required')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.monotonic();deadline=start+a.hours*3600-30
    device=c.devcheck();check_prepared(a.repo,a.prepared)
    config={'version':'3.1','batch':int(os.environ.get('MICORE_V3_BATCH','512')),'torch':str(torch.__version__),'hip':str(torch.version.hip),'gpu':torch.cuda.get_device_name(0),'python':platform.python_version(),'fit':dense.FIT,'gate':dense.GATE,'dev':dense.DEV,'reserved':[351,500],'order':ORDER.tolist(),'free':FREE,'seeds':SEEDS,'epochs':a.epochs,'prepared_sha':sha(a.prepared),'scripts':{str(p.name):sha(p) for p in [Path(__file__),Path(c.__file__),Path(dense.__file__),Path(dense.d.__file__),Path(__file__).with_name('prepare.py')]},'scientific_status':'exploratory_only'}
    config=json.loads(json.dumps(config))
    if (out/'run.json').exists():
        if json.loads((out/'run.json').read_text())!=config:raise ValueError('resume configuration mismatch')
    else:atomic(out/'run.json',config)
    ledger=json.loads((out/'ledger.json').read_text()) if (out/'ledger.json').exists() else []
    def task(name,fn):
        c.check(deadline);p=out/name;p.mkdir(exist_ok=True)
        if any(j['task']==name and j['status']=='complete' for j in ledger):
            mark=p/'COMPLETE.json'
            if not mark.exists():raise ValueError(f'missing completion marker {name}')
            files=json.loads(mark.read_text())
            if not files or any(not (p/k).is_file() or sha(p/k)!=h for k,h in files.items()):raise ValueError(f'completed job integrity failure {name}')
            return p
        (p/'error.txt').unlink(missing_ok=True)
        t=time.monotonic();atomic(out/'active_task.json',{'task':name,'status':'running'});print('START',name,flush=True)
        try:
            fn(p)
            files={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name not in ['COMPLETE.json','error.txt','model.tmp']}
            if not files:raise ValueError('no job evidence')
            atomic(p/'COMPLETE.json',files)
            status='complete';msg=None
        except c.Deadline:status='incomplete';msg='deadline'
        except Exception as exc:status='failed';msg=str(exc);(p/'error.txt').write_text(traceback.format_exc())
        ledger.append(dict(task=name,status=status,seconds=time.monotonic()-t,message=msg));atomic(out/'ledger.json',ledger);atomic(out/'active_task.json',ledger[-1]);print(name,status,msg,flush=True)
        if status=='incomplete':raise c.Deadline(msg)
        if status=='failed':raise RuntimeError(name+': '+msg)
        return p
    status='failed'
    (out/'fatal.txt').unlink(missing_ok=True)
    try:
        print('LOAD DENSE DATA',flush=True);tr=dense.load(a.repo,'training',dense.FIT,True);ga=dense.load(a.repo,'training',dense.GATE);dv=dense.load(a.repo,'testing',dense.DEV)
        x=tr.pop('x')[:,:,ORDER];g=ga.pop('x')[:,:,ORDER];v=dv.pop('x')[:,:,ORDER]
        mu,sd=dense.scaler(x);x-=mu;x/=sd;g=c.norm(g,mu,sd);v=c.norm(v,mu,sd);np.savez(out/'scaler.npz',mean=mu,std=sd,order=ORDER);atomic(out/'data_counts.json',{'train_windows':len(x),'gate_episodes':len(g),'dev_episodes':len(v),'eval_points':len(dense.OFF),'ordered_channels':[tr['channels'][i] for i in ORDER]})
        def model_for(free,kind,seed):
            name=f'f{free}_{kind}_{seed}_train';p=task(name,lambda p:train(x,tr['y'],free,kind,seed,device,deadline,a.epochs,p));model=Net(kind).to(device);model.load_state_dict(torch.load(p/'model.pt',map_location=device)['model']);return model.eval()
        def ev(model,free,kind,seed,split,policy,budget,when,hier=False,stress='clean'):
            name=f'f{free}_{kind}_{seed}_{split}_{policy}_b{budget}_{when}_h{int(hier)}_{stress}'
            ds,arr=(ga,g) if split=='gate' else (dv,v)
            def run(p):
                m,t=evaluate(model,ds,arr,free,budget,policy,when,seed,deadline,device,hier,stress);np.savez_compressed(p/'trace.npz',**t);atomic(p/'metrics.json',m)
            p=task(name,run);return json.loads((p/'metrics.json').read_text())
        head={};pointwise={}
        for free in FREE:
            model=model_for(free,'tcn',11)
            zero=ev(model,free,'tcn',11,'gate','fixed',0,'early')
            oracle=ev(model,free,'tcn',11,'gate','oracle',5,'early')
            head[free]=oracle['early_accuracy']-zero['early_accuracy']
            apath=task(f'f{free}_gate_observability',lambda p:atomic(p/'observability.json',observability(model,g,ga,free,device,deadline)))
            pointwise[free]=json.loads((apath/'observability.json').read_text())
            for policy,b,when in [('fixed',0,'early'),('oracle',5,'early'),('fixed',5,'early'),('fixed_repeat',5,'early'),('random',5,'early'),('entropy',5,'early'),('decision',5,'early'),('decision',5,'uniform'),('decision',5,'trigger')]:
                ev(model,free,'tcn',11,'dev',policy,b,when)
            del model;torch.cuda.empty_cache()
        # Keep the original and most restrictive configuration even if greedy headroom is small.
        selected=sorted({8,33}|{f for f in FREE if max(head[f],pointwise[f]['pointwise_headroom_pp']/100)>=.01})
        atomic(out/'branch_decision.json',{'gate_oracle_early_accuracy_delta':head,'gate_pointwise_observability':pointwise,'threshold':.01,'selected':selected,'note':'Always expand 8 and 33 as anchor controls. Other configurations use either gate greedy or optional one-query pointwise headroom. Neither is a mathematical upper bound on sequential acquisition.'})
        # Dedicated nominal detector and stability controls even if no acquisition headroom.
        for free in sorted(set(selected+[33])):
            for kind in ['tcn','gru']+(['transformer'] if free in selected else []):
                for seed in SEEDS:
                    model=model_for(free,kind,seed)
                    for hier in [False,True]:
                        ev(model,free,kind,seed,'dev','fixed',0,'early',hier)
                    if free in selected:
                        for budget in [1,3,5,10,19]:
                            for policy in ['fixed','random','entropy','decision']:
                                ev(model,free,kind,seed,'dev',policy,budget,'early')
                        for when in ['uniform','trigger']:
                            for pol in ['fixed','random','entropy','decision']:
                                ev(model,free,kind,seed,'dev',pol,5,when)
                    for stress in ['drop30','noise03']:
                        for hier in [False,True]:
                            ev(model,free,kind,seed,'dev','fixed',0,'early',hier,stress)
                        if free in selected:ev(model,free,kind,seed,'dev','decision',5,'early',True,stress)
                    del model;torch.cuda.empty_cache()
        status='finished_scheduled_jobs'
    except c.Deadline:status='time_budget_reached'
    except Exception:(out/'fatal.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        # Conditional on shared numeric grouping; independence remains unverified.
        paired={}
        for mp in out.glob('f*_dev_*_b*_*/metrics.json'):
            key=mp.parent.name
            if '_b0_' in key:continue
            prefix=key.split('_dev_')[0];hier=key.split('_h')[-1].split('_')[0];stress=key.rsplit('_',1)[-1]
            base=out/f'{prefix}_dev_fixed_b0_early_h{hier}_{stress}'/'metrics.json'
            if not base.exists():continue
            aa=json.loads(mp.read_text())['group_early_accuracy'];bb=json.loads(base.read_text())['group_early_accuracy']
            if set(aa)!=set(bb):continue
            delta=np.array([aa[k]-bb[k] for k in sorted(aa)]);rng=np.random.default_rng(123);boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
            paired[key]={'n_numeric_groups':len(delta),'mean_delta_pp':float(delta.mean()*100),'descriptive_group_bootstrap_95_pp':(np.quantile(boot,[.025,.975])*100).tolist()}
        atomic(out/'paired_exploratory.json',paired)
        atomic(out/'summary.json',{'status':status,'seconds_this_invocation':time.monotonic()-start,'completed':len(set(j['task'] for j in ledger if j['status']=='complete')),'failed_attempts':sum(j['status']=='failed' for j in ledger),'incomplete_attempts':sum(j['status']=='incomplete' for j in ledger),'scientific_status':'exploratory_only'})
    if status=='failed':raise SystemExit(1)
    if status=='time_budget_reached':raise SystemExit(124)
if __name__=='__main__':main()
