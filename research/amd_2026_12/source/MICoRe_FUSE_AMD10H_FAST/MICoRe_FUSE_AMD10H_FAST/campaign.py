"""Time-bounded exploratory benchmark campaign; never opens reserved calibration/test IDs."""
import argparse, json, os, time, random, pathlib, subprocess, hashlib, platform, traceback, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from prepare import atomic, sha, PIN, DATASETS, verify, check_prepared
from data import read_tep, physical, TRAIN, DEV, CAL, TEST, WINDOW, OFFSETS
P=pathlib.Path
class Deadline(Exception):pass
def check(deadline):
    if time.monotonic()>=deadline:raise Deadline('wall-clock deadline')
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def devcheck(allow_cpu=False):
    if not allow_cpu and (not torch.cuda.is_available() or not torch.version.hip):raise RuntimeError('AMD ROCm GPU required; refusing CPU fallback')
    d=torch.device('cuda' if torch.cuda.is_available() else 'cpu');x=torch.randn(32,32,device=d,requires_grad=True);(x@x.T).mean().backward()
    if not torch.isfinite(x.grad).all():raise RuntimeError('device numerical check failed')
    return d
class Model(nn.Module):
    def __init__(self,d,k,kind='gru',width=64,adj=None):
        super().__init__();self.kind=kind
        if kind=='gru': self.enc=nn.GRU(2*d,width,batch_first=True)
        elif kind=='graph':
            if adj is None or np.asarray(adj).shape!=(d,d):raise ValueError('graph shape')
            A=torch.as_tensor(adj,dtype=torch.float32);self.register_buffer('A',A/A.sum(1,keepdim=True).clamp_min(1));self.enc=nn.GRU(4*d,width,batch_first=True)
        elif kind=='tcn':self.enc=nn.Sequential(nn.Conv1d(2*d,width,3,padding=1),nn.GELU(),nn.Conv1d(width,width,3,padding=1),nn.GELU())
        elif kind=='mlp':self.enc=nn.Sequential(nn.Linear(4*d,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        else:raise ValueError(kind)
        self.cls=nn.Linear(width,k);self.pred=nn.Linear(width,2*d)
    def encode_input(self,x,m):
        v=torch.where(m,x,0.);mf=m.float();z=torch.cat((v,mf),-1)
        if self.kind=='graph':z=torch.cat((z,v@self.A.T,mf@self.A.T),-1)
        return v,mf,z
    def forward(self,x,m):
        # Only revealed values reach any encoder. NaN is never an observed reading.
        v,mf,z=self.encode_input(x,m)
        if self.kind=='graph':
            h=self.enc(z)[0][:,-1]
        elif self.kind=='gru':h=self.enc(z)[0][:,-1]
        elif self.kind=='tcn':h=self.enc(z.transpose(1,2)).mean(-1)
        else:h=self.enc(torch.cat((v[:,-1],mf[:,-1],v.sum(1)/mf.sum(1).clamp_min(1),mf.mean(1)),-1))
        mu,raw=self.pred(h).chunk(2,-1);return self.cls(h),mu,raw.clamp(-3,2)
def mask_train(x,free):
    b,t,d=x.shape;m=torch.rand((b,t,d),device=x.device)<(torch.rand((b,1,1),device=x.device)*.28);m[:,:,:free]=True
    # Include full-current and no-paid regimes without revealing a whole historical channel for one query.
    u=torch.rand(b,device=x.device);m[u<.15,:,free:]=False;m[u>.85,-1,free:]=True
    return m & torch.isfinite(x)
def scale_fit(x):
    flat=x.reshape(-1,x.shape[-1]).astype(np.float64);mu=np.nanmean(flat,0);sd=np.nanstd(flat,0);sd=np.where(sd>1e-6,sd,1)
    if not np.isfinite(mu).all() or not np.isfinite(sd).all():raise ValueError('nonfinite scaler')
    return mu.astype(np.float32),sd.astype(np.float32)
def norm(x,mu,sd):return ((x-mu)/sd).astype(np.float32)
def fit(x,y,k,free,kind,device,deadline,epochs,seedval,out,adj=None):
    seed(seedval);model=Model(x.shape[-1],k,kind,adj=adj).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001);xt=torch.from_numpy(x);yt=torch.from_numpy(y.astype(np.int64));history=[];n=len(x)
    # Small datasets fit comfortably in MI300X HBM; avoid per-batch host indexing/transfers.
    resident=False
    if device.type=='cuda':
        free_bytes,_=torch.cuda.mem_get_info(device)
        if xt.numel()*xt.element_size()+yt.numel()*yt.element_size()<min(free_bytes//4,8*1024**3):
            xt=xt.to(device);yt=yt.to(device);resident=True
    batch=int(os.environ.get('MICORE_TRAIN_BATCH','256'))
    if batch<1:raise ValueError('MICORE_TRAIN_BATCH must be positive')
    atomic(out/'training_settings.json',{'batch':batch,'gpu_resident_data':resident,'precision':'float32','seed':seedval})
    for epoch in range(epochs):
        total=torch.zeros((),device=device);count=0
        for ids in torch.randperm(n,device=xt.device).split(batch):
            check(deadline);a=xt[ids].to(device);b=yt[ids].to(device);m=mask_train(a,free);logit,mu,ls=model(a,m);hidden=~m[:,-1]&torch.isfinite(a[:,-1]);target=torch.where(hidden,a[:,-1],mu.detach());nll=((target-mu).square()*torch.exp(-2*ls)/2+ls);loss=F.cross_entropy(logit,b)+.15*(nll*hidden).sum()/hidden.sum().clamp_min(1)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=loss.detach()*len(ids);count+=len(ids)
        history.append({'epoch':epoch+1,'loss':float(total.cpu())/count});atomic(out/'epochs.json',history);tmp=out/'model.tmp';torch.save({'model':model.state_dict(),'kind':kind,'epoch':epoch+1},tmp);tmp.replace(out/'model.pt')
    return model.eval()
def entropy(p):return -(p*p.clamp_min(1e-9).log()).sum(-1)
@torch.no_grad()
def recurrent_prefix(model,x,m):
    # Cached state covers ONLY preceding revealed samples. A current-sample query
    # changes the final recurrent input but never this prefix.
    if model.kind not in ('gru','graph') or x.shape[1]<2:return None
    _,_,z=model.encode_input(x[:,:-1],m[:,:-1]);return model.enc(z)[1]
@torch.no_grad()
def current_prediction(model,x,m,prefix=None):
    if prefix is None:return model(x,m)
    _,_,z=model.encode_input(x[:,-1:],m[:,-1:]);h=model.enc(z,prefix)[0][:,-1]
    mu,raw=model.pred(h).chunk(2,-1);return model.cls(h),mu,raw.clamp(-3,2)
@torch.no_grad()
def hypothetical_probabilities(model,x,m,ii,jj,q,mu,ls,prefix=None):
    chunks=[];limit=int(os.environ.get('MICORE_HYP_BATCH','2048' if x.is_cuda else '512'))
    if limit<1:raise ValueError('MICORE_HYP_BATCH must be positive')
    for start in range(0,len(ii),limit):
        i=ii[start:start+limit];j=jj[start:start+limit];r=torch.arange(len(i),device=x.device)
        # GRU/graph: evaluate one recurrent step for each hypothetical reading;
        # other architectures keep exact full-window behavior in bounded chunks.
        hyp=(x[i,-1:] if prefix is not None else x[i]).clone();hm=(m[i,-1:] if prefix is not None else m[i]).clone()
        hyp[r,-1,j]=mu[i,j]+q[start:start+limit]*ls[i,j].exp();hm[r,-1,j]=True
        h=prefix[:,i].contiguous() if prefix is not None else None
        chunks.append(current_prediction(model,hyp,hm,h)[0].softmax(-1))
    return torch.cat(chunks,0)
@torch.no_grad()
def pick(model,x,m,paid,policy,rng,signature=None,prefix=None):
    # x is a masked buffer, not the unrevealed truth. Candidate readings come from learned conditional distribution.
    b,t,d=x.shape;n=len(paid)
    if policy=='random':return torch.from_numpy(rng.random((b,n)).astype(np.float32)).to(x.device)
    if policy=='fixed':return -torch.arange(n,device=x.device,dtype=torch.float32)[None].expand(b,-1)
    logit,mu,ls=current_prediction(model,x,m,prefix);p=logit.softmax(-1);a=torch.tensor(paid,device=x.device)
    if policy=='structural':
        if signature is None:raise ValueError('no verified physical signatures')
        sig=torch.as_tensor(signature,device=x.device)[:,a];top=p.topk(2).indices;return (sig[top[:,0]]-sig[top[:,1]]).abs()
    # 3-point normal quadrature; equal compute for entropy and decision-aware policy.
    ii=torch.arange(b,device=x.device).repeat_interleave(n*3);jj=a.repeat_interleave(3).repeat(b);q=torch.tensor([-math.sqrt(3),0.,math.sqrt(3)],device=x.device).repeat(b*n)
    pp=hypothetical_probabilities(model,x,m,ii,jj,q,mu,ls,prefix).reshape(b,n,3,-1);w=torch.tensor([1/6,2/3,1/6],device=x.device)
    gain=entropy(p)[:,None]-(entropy(pp)*w).sum(-1)
    if policy=='entropy':return gain
    # Bayes classification value; high disagreement with existing top hypothesis penalized unless supported.
    if policy in ('decision','physics','shuffled_physics'):
        improvement=(pp.max(-1).values*w).sum(-1)-p.max(-1).values[:,None]
        score=improvement+.25*gain
        if policy in ('physics','shuffled_physics'):
            if signature is None:raise ValueError('no verified physical signature')
            sig=torch.as_tensor(signature,device=x.device)[:,a];top=p.topk(2).indices;score+=.1*(sig[top[:,0]]-sig[top[:,1]]).abs()
        return score
    raise ValueError(policy)
@torch.no_grad()
def episode(model,truth,free,budget,policy,rng,deadline,device,offsets=None,signature=None,stress='clean',stress_rng=None):
    # truth isolated within replay, queries at current endpoint only; paid readings persist until outside history.
    stress_rng=rng if stress_rng is None else stress_rng
    x=torch.from_numpy(truth).to(device);b,L,d=x.shape;visible=torch.zeros_like(x);m=torch.zeros_like(x,dtype=torch.bool);available=torch.isfinite(x)
    if stress=='drop30':available &= torch.from_numpy(stress_rng.random(tuple(x.shape))>=.3).to(device)
    elif stress=='noise03':x=x+torch.from_numpy(stress_rng.normal(0,.3,tuple(x.shape)).astype(np.float32)).to(device)
    elif stress=='bias':x=x.clone();x[:,:,free:]+=.5
    elif stress=='outage':available[:,:,free:free+max(1,(d-free)//2)]=False
    elif stress=='drift':x=x.clone();x[:,:,free:]+=torch.linspace(0,1,L,device=device)[None,:,None]
    elif stress=='stale3':
        x=torch.cat((torch.full_like(x[:,:3],float('nan')),x[:,:-3]),1);available=torch.isfinite(x)
    elif stress=='stuck':x=x.clone();x[:,:,free:free+1]=x[:,:1,free:free+1]
    elif stress!='clean':raise ValueError(stress)
    # Reveal free sensors only through current causal slice (never pass full visible array to policy).
    visible[:,:,:free]=torch.where(available[:,:,:free],x[:,:,:free],0.);m[:,:,:free]=available[:,:,:free]
    endpoints=[WINDOW-1+(o-offsets[0]) for o in offsets] if offsets is not None else [L-1];paid=list(range(free,d));probs=[];cost=[];before=[];chosen=[];pred_error=[];spent=torch.zeros(b,dtype=torch.int64,device=device)
    for step,e in enumerate(endpoints):
        check(deadline);start=e-WINDOW+1;v=visible[:,start:e+1];mm=m[:,start:e+1];prefix=recurrent_prefix(model,v,mm);before.append(current_prediction(model,v,mm,prefix)[0].softmax(-1).cpu().numpy());quota=(budget*(step+1))//len(endpoints)-budget*step//len(endpoints);attempted=torch.zeros(b,len(paid),dtype=torch.bool,device=device);quota=min(quota,len(paid))
        for _ in range(quota):
            check(deadline);score=pick(model,v,mm,paid,policy,rng,signature,prefix);score=score.masked_fill(attempted,-torch.inf);j=score.argmax(1);a=torch.as_tensor(paid,device=device)[j];i=torch.arange(b,device=device);attempted[i,j]=True
            # Record predictor error only after acquisition; it never feeds policy.
            _,mu,_=current_prediction(model,v,mm,prefix);ok=available[i,e,a];pred_error.extend((mu[i,a][ok]-x[i,e,a][ok]).abs().cpu().tolist());visible[i,e,a]=torch.where(ok,x[i,e,a],0.);m[i,e,a]=ok;spent+=1;chosen.append(a.cpu().numpy())
        probs.append(current_prediction(model,v,mm,prefix)[0].softmax(-1).cpu().numpy());cost.append(spent.cpu().numpy().copy())
    return np.stack(probs,1),np.stack(before,1),np.stack(cost,1),float(np.mean(pred_error)) if pred_error else None

def revision(p,y,threshold):
    # No truth in decision function; offline accounting distinguishes changes from evolving truth.
    z=p.argmax(-1);conf=p.max(-1);comm=z[:,0].copy();out=[comm.copy()];accept=np.zeros_like(z,dtype=bool)
    for t in range(1,z.shape[1]):
        old=comm.copy();go=(z[:,t]!=old)&(conf[:,t]>=threshold);comm=np.where(go,z[:,t],old);accept[:,t]=go;out.append(comm.copy())
    out=np.stack(out,1);prev=out[:,:-1];truth=y[:,1:];changes=accept[:,1:];hr=changes&(prev==truth)&(out[:,1:]!=truth);br=changes&(prev!=truth)&(out[:,1:]==truth);miss=(~changes)&(prev!=truth)&(z[:,1:]==truth)
    return out,hr,br,miss

def metrics(p,before,cost,y,groups,classes):
    pred=p.argmax(-1);pre=before.argmax(-1);correct=pred==y;initial=pre==y;fixed=(~initial)&correct;harm=initial&(~correct);d={'macro_f1_by_step':[float(f1_score(y[:,j],pred[:,j],labels=np.unique(y[:,j]),average='macro',zero_division=0)) for j in range(y.shape[1])],'class_support_by_step':[[int((y[:,j]==k).sum()) for k in range(len(classes))] for j in range(y.shape[1])],'accuracy_by_step':correct.mean(0).tolist(),'mean_cost_by_step':cost.mean(0).tolist(),'beneficial_acquisition_changes':int(fixed.sum()),'harmful_acquisition_changes':int(harm.sum()),'n_groups':int(len(np.unique(groups))),'n_episodes':len(y),'confusion_final':confusion_matrix(y[:,-1],pred[:,-1],labels=list(range(len(classes)))).tolist()}
    if y.shape[1]>1:
        d['revision']={}
        for name,th in [('always',0),('conf50',.5),('conf70',.7),('conf80',.8),('conf90',.9),('conf95',.95),('never',2)]:
            out,hr,br,miss=revision(p,y,th);d['revision'][name]={'harmful':int(hr.sum()),'beneficial':int(br.sum()),'missed_candidate_corrections':int(miss.sum()),'episodes_with_harm':int(hr.any(1).sum()),'groups_with_harm':int(len(np.unique(groups[hr.any(1)]))),'accuracy_by_step':(out==y).mean(0).tolist(),'accepted_revisions':int((out[:,1:]!=out[:,:-1]).sum())}
        # Selective commitment/defer reference; abstention is never treated as correct.
        d['selective_commitment']={str(th):{'coverage':float((p.max(-1)>=th).mean()),'accuracy_all':float(((p.max(-1)>=th)&correct).mean()),'accuracy_committed':float(correct[p.max(-1)>=th].mean()) if (p.max(-1)>=th).any() else None} for th in [.5,.7,.9,.95]}
        # Truth-aware revision oracle (nondeployable) sees candidate and prior label, not arbitrary hidden classes.
        oc=pred[:,0].copy();oh=ob=0
        for j in range(1,y.shape[1]):
            choose=(oc!=y[:,j])&(pred[:,j]==y[:,j]);ob+=int(choose.sum());oc=np.where(choose,pred[:,j],oc)
        d['revision_oracle']={'beneficial':ob,'harmful':oh,'note':'truth-aware hindsight reference, not deployable'}
        # correct isolation evaluated at fixed checkpoints only; report unresolved separately.
        faulty=y[:,-1]!=0;post=np.array(OFFSETS)>0;ok=correct[:,post]&faulty[:,None];hit=ok.any(1);times=np.array(OFFSETS)[post]*3;d['early_isolation']={'detected':int(hit.sum()),'faulty_episodes':int(faulty.sum()),'mean_minutes_among_detected':float(times[ok[hit].argmax(1)].mean()) if hit.any() else None,'unresolved':int((faulty&~hit).sum()),'pre_fault_false_alarm_rate':float((pred[:,~post]!=0).mean())}
    return d

def evaluate(model,ds,scaled,policy,budget,device,deadline,seedval,stress='clean',sig=None):
    p=[];b=[];c=[];errors=[];offsets=OFFSETS if scaled.shape[1]>WINDOW else None;rng=np.random.default_rng(seedval)
    batch=int(os.environ.get("MICORE_EVAL_BATCH","128" if device.type=="cuda" else "64"))
    if batch<1:raise ValueError("MICORE_EVAL_BATCH must be positive")
    stress_rng=np.random.default_rng(seedval+100003)
    for z in range(0,len(scaled),batch):
        q,w,e,pe=episode(model,scaled[z:z+batch],ds['free'],budget,policy,rng,deadline,device,offsets,sig,stress,stress_rng);p.append(q);b.append(w);c.append(e);errors.append(pe)
    p=np.concatenate(p);b=np.concatenate(b);c=np.concatenate(c);y=np.repeat(ds['y'][:,None],p.shape[1],1)
    if offsets is not None:y[:,np.array(offsets)<=0]=0
    m=metrics(p,b,c,y,ds['group'],ds['classes']);m['mean_batch_predictor_abs_error']=float(np.mean([e for e in errors if e is not None])) if any(e is not None for e in errors) else None
    return m,dict(prob=p,before=b,cost=c,y=y,group=ds['group'])

def full_reference(model,ds,x,device,deadline):
    p=[];ends=[WINDOW-1+o-OFFSETS[0] for o in OFFSETS] if x.shape[1]>WINDOW else [WINDOW-1]
    with torch.no_grad():
        for z in range(0,len(x),256):
            check(deadline);a=torch.from_numpy(x[z:z+256]).to(device);p.append(np.stack([model(a[:,e-WINDOW+1:e+1],torch.isfinite(a[:,e-WINDOW+1:e+1]))[0].softmax(-1).cpu().numpy() for e in ends],1))
    p=np.concatenate(p);y=np.repeat(ds['y'][:,None],len(ends),1)
    if len(ends)>1:y[:,np.array(OFFSETS)<=0]=0
    return {'accuracy_by_step':(p.argmax(-1)==y).mean(0).tolist(),'macro_f1_by_step':[float(f1_score(y[:,j],p[:,j].argmax(-1),labels=np.unique(y[:,j]),average='macro',zero_division=0)) for j in range(len(ends))],'note':'full-history sensor access reference, not a deployable budget or mathematical upper bound'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=P,required=True);ap.add_argument('--prepared',type=P,required=True);ap.add_argument('--out',type=P,required=True);ap.add_argument('--hours',type=float,default=10);ap.add_argument('--allow-cpu',action='store_true');ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--dtu-root',type=P);ap.add_argument('--dtu-schema-review',type=P);a=ap.parse_args();
    if a.hours<=0 or a.epochs<=0:ap.error('positive hours and epochs required')
    if bool(a.dtu_root)!=bool(a.dtu_schema_review):ap.error('DTU requires both root and schema review')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);
    if any(out.iterdir()):raise SystemExit('output directory must be empty; preserve previous evidence')
    start=time.monotonic();deadline=start+a.hours*3600-30;device=devcheck(a.allow_cpu);repo=a.repo.resolve()
    prep=check_prepared(repo,a.prepared)
    atomic(out/'run.json',{'status':'exploratory_only','device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'torch':torch.__version__,'hip':torch.version.hip,'python':platform.python_version(),'repo_commit':PIN,'prep_sha256':sha(a.prepared),'script_hashes':{p.name:sha(p) for p in P(__file__).parent.glob('*.py')},'config':{'epochs':a.epochs,'hours':a.hours,'train_batch':int(os.environ.get('MICORE_TRAIN_BATCH','256')),'eval_batch':int(os.environ.get('MICORE_EVAL_BATCH','128' if device.type=='cuda' else '64')),'hyp_batch':int(os.environ.get('MICORE_HYP_BATCH','2048' if device.type=='cuda' else '512')),'train_groups':TRAIN,'development_groups':DEV,'reserved_calibration':CAL,'reserved_test':TEST,'offsets':OFFSETS,'seeds':[11,23,47]},'note':'Published real physical and simulation benchmarks; no new confirmatory result or certificate. Old physical test records reused for exploration.'})
    ledger=[]
    def task(name,fn):
        check(deadline);t=time.monotonic();p=out/name;p.mkdir(parents=True,exist_ok=True)
        print('START',name,flush=True);atomic(out/'active_task.json',{'task':name,'status':'running'})
        try:fn(p);status='complete';msg=None
        except Deadline:status='incomplete_deadline';msg='wall clock limit'
        except Exception as e:status='failed';msg=str(e);(p/'error.txt').write_text(traceback.format_exc())
        ledger.append({'task':name,'status':status,'seconds':time.monotonic()-t,'message':msg});atomic(out/'ledger.json',ledger);print(name,status,msg,flush=True);atomic(out/'active_task.json',{'task':name,'status':status})
        if status=='incomplete_deadline':raise Deadline(msg)
        return status=='complete'
    try:
        tr=read_tep(repo,'training',TRAIN,train=True);va=read_tep(repo,'testing',DEV);mu,sd=scale_fit(tr['x']);x=norm(tr['x'],mu,sd);v=norm(va['x'],mu,sd);np.savez(out/'tep_scaler.npz',mean=mu,std=sd,channels=tr['channels'])
        # Prioritize one complete core model, then seeds/backbones; each result is atomic.
        for kind,s in [('gru',11),('gru',23),('gru',47),('mlp',11),('tcn',11)]:
            key=f'tep_{kind}_{s}';holder={}
            def train_job(p):holder['m']=fit(x,tr['y'],len(tr['classes']),tr['free'],kind,device,deadline,a.epochs,s,p)
            if not task(key+'_train',train_job):
                if key=='tep_gru_11':raise RuntimeError('Primary TEP training failed; see ledger')
                continue
            model=holder['m'];task(key+'_full_reference',lambda p:atomic(p/'metrics.json',full_reference(model,va,v,device,deadline)))
            for budget in [0,2,5,10,19]:
                for policy in (['fixed'] if budget==0 else ['fixed','random','entropy','decision']):
                    def ev(p):
                        m,trace=evaluate(model,va,v,policy,budget,device,deadline,s);atomic(p/'metrics.json',m);np.savez_compressed(p/'trace.npz',**trace)
                    task(f'{key}_{policy}_b{budget}',ev)
            if kind=='gru' and s==11:
                # Physical evaluations are run before lower-priority repeated backbones.
                for dataset in ['chambers','liuice']:
                    try:tt,vv=physical(repo,dataset);mm,ss=scale_fit(tt['x']);xx=norm(tt['x'],mm,ss);zz=norm(vv['x'],mm,ss);h={}
                    except Exception as exc:ledger.append({'task':dataset+'_data','status':'failed','message':str(exc)});atomic(out/'ledger.json',ledger);continue
                    def tj(p):h['m']=fit(xx,tt['y'],len(tt['classes']),tt['free'],'gru',device,deadline,a.epochs,11,p)
                    if not task(dataset+'_train',tj):continue
                    policies=['fixed','random','entropy','decision']+(['structural','physics','shuffled_physics'] if dataset=='chambers' else [])
                    for bgt in range(1,len(tt['channels'])-tt['free']+1):
                        for pol in policies:
                            sig=tt['signature'];sig=sig[np.random.default_rng(17).permutation(len(sig))] if pol=='shuffled_physics' else sig
                            def ej(p):
                                me,trace=evaluate(h['m'],vv,zz,pol,bgt,device,deadline,17,sig=sig);atomic(p/'metrics.json',me);np.savez_compressed(p/'trace.npz',**trace)
                            task(f'{dataset}_{pol}_b{bgt}',ej)
                    if dataset=='chambers':
                        # Projection of the published target-to-sensor reachability signatures.
                        # Not a claimed direct physical adjacency; compare same-sized architecture with shuffled labels and self only.
                        sig=tt['signature'];A=((sig.T@sig)>0).astype(np.float32);np.fill_diagonal(A,1);perm=np.random.default_rng(17).permutation(len(A));graphs={'physical_projection':A,'shuffled_projection':A[perm][:,perm],'self_only':np.eye(len(A),dtype=np.float32)}
                        atomic(out/'chambers_graphs.json',{k:v.tolist() for k,v in graphs.items()})
                        for gname,adj in graphs.items():
                            gh={}
                            def gj(p):gh['m']=fit(xx,tt['y'],len(tt['classes']),tt['free'],'graph',device,deadline,a.epochs,11,p,adj)
                            if task('chambers_graph_'+gname+'_train',gj):
                                def ge(p):
                                    me,trace=evaluate(gh['m'],vv,zz,'decision',2,device,deadline,17);atomic(p/'metrics.json',me);np.savez_compressed(p/'trace.npz',**trace)
                                task('chambers_graph_'+gname+'_eval',ge)
                if a.dtu_root:
                    try:
                        from dtu import extract
                        dt,dv,settings=extract(a.dtu_root,a.dtu_schema_review);dm,dsd=scale_fit(dt['x']);dx=norm(dt['x'],dm,dsd);dz=norm(dv['x'],dm,dsd);dh={};atomic(out/'dtu_settings.json',{'modes':[1,2],'magnitudes':settings,'schema_review_sha256':sha(a.dtu_schema_review)})
                    except Exception as exc:ledger.append({'task':'dtu_data','status':'failed','message':str(exc)});atomic(out/'ledger.json',ledger)
                    else:
                        def dtj(p):dh['m']=fit(dx,dt['y'],len(dt['classes']),dt['free'],'gru',device,deadline,a.epochs,11,p)
                        if task('dtu_train_mode1',dtj):
                            for bgt in [0,5,10,19]:
                                for pol in (['fixed'] if bgt==0 else ['fixed','random','entropy','decision']):
                                    def dej(p):
                                        me,trace=evaluate(dh['m'],dv,dz,pol,bgt,device,deadline,17);atomic(p/'metrics.json',me);np.savez_compressed(p/'trace.npz',**trace)
                                    task(f'dtu_mode2_{pol}_b{bgt}',dej)
                else:ledger.append({'task':'dtu_data','status':'skipped_not_staged','message':'optional verified two-mode data not supplied'});atomic(out/'ledger.json',ledger)
                for stress in ['drop30','noise03','bias','outage','drift','stale3','stuck']:
                    for policy in ['entropy','decision']:
                        def ev(p):
                            m,trace=evaluate(model,va,v,policy,10,device,deadline,111,stress);atomic(p/'metrics.json',m);np.savez_compressed(p/'trace.npz',**trace)
                        task(f'{key}_{stress}_{policy}',ev)
        for fraction in [.1,.25,.5]:
            selected=set(np.random.default_rng(29).permutation(TRAIN)[:max(1,round(len(TRAIN)*fraction))]);take=np.isin(tr['group'],list(selected));submu,subsd=scale_fit(tr['x'][take]);subx=norm(tr['x'][take],submu,subsd);subv=norm(va['x'],submu,subsd);hd={};key=f'tep_data_eff_{int(fraction*100)}'
            def de_train(p):hd['m']=fit(subx,tr['y'][take],len(tr['classes']),tr['free'],'gru',device,deadline,a.epochs,11,p);atomic(p/'groups.json',[int(i) for i in sorted(selected)])
            if task(key+'_train',de_train):
                for pol in ['entropy','decision']:
                    def de_eval(p):
                        me,trace=evaluate(hd['m'],va,subv,pol,10,device,deadline,11);atomic(p/'metrics.json',me);np.savez_compressed(p/'trace.npz',**trace)
                    task(key+'_'+pol,de_eval)
        status='finished_scheduled_jobs'
    except Deadline:status='time_budget_reached'
    except Exception:status='failed';(out/'fatal.txt').write_text(traceback.format_exc())
    if status=='finished_scheduled_jobs' and any(i['status']=='failed' for i in ledger):status='finished_with_failures'
    atomic(out/'summary.json',{'status':status,'seconds':time.monotonic()-start,'completed':sum(i['status']=='complete' for i in ledger),'failed':sum(i['status']=='failed' for i in ledger),'incomplete':sum(i['status'].startswith('incomplete') for i in ledger),'scientific_status':'exploratory_only','peak_gpu_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None})
    if status in ('failed','finished_with_failures'):raise SystemExit(1)
if __name__=='__main__':main()
