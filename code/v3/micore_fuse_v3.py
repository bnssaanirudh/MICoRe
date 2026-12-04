"""MICoRe-FUSE V3 research workbench. Self-contained std NumPy/SciPy/sklearn.
NOT a claim of identifiability: measurement channels are aligned to mechanism indices by construction.
No truth arrays or held-out query samples are accepted by fit methods.
"""
from __future__ import annotations
import hashlib, json, time, os, platform, warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

VERSION = '3.0.0-q1-workbench'
DEV_SEEDS = [11,23,37,41,53]
PAPER_SEEDS = [1009,1013,1019,1021,1031,1033,1039,1049,1051,1061,1063,1069,1087,1091,1093,1097,1103,1109,1117,1123]
SEEDS = DEV_SEEDS + PAPER_SEEDS

def derived_seed(*parts):
    return int(hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:8],16)

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def assert_disjoint(*groups):
    sets = [set(np.asarray(g.ids).tolist()) for g in groups]
    assert all(len(t)==len(g.ids) for t,g in zip(sets,groups)), 'Duplicate sample IDs within split'
    for i in range(len(sets)):
        for j in range(i+1,len(sets)):
            assert not sets[i].intersection(sets[j]), f'DATA LEAKAGE split {i} vs {j}'

@dataclass
class Obs:
    x: np.ndarray      # (n, two source views, d aligned channels)
    m: np.ndarray      # (n, 2) boolean observed source mask
    ids: np.ndarray    # immutable unique string IDs
    split: str
    regime: str
    def __post_init__(self):
        self.x=np.asarray(self.x,dtype=float); self.m=np.asarray(self.m,dtype=bool)
        self.ids=np.asarray(self.ids,dtype=str)
        assert self.x.ndim==3 and self.x.shape[1]==2
        assert self.m.shape==(len(self.x),2) and len(self.ids)==len(self.x)
        assert np.all(self.m.any(axis=1)), 'Rows with no source should be explicitly excluded'
        assert np.isfinite(self.x).all(), 'Observations must be finite'
        assert len(set(self.ids))==len(self.ids)

@dataclass
class Truth:
    s: np.ndarray
    z: np.ndarray
    target: tuple
    actual_graph: np.ndarray

class World:
    def __init__(self, seed=11,d=8,edge_prob=.24,graph=None):
        self.seed=int(seed);self.d=int(d)
        rng=np.random.default_rng(derived_seed(seed,'world'))
        self.a=(rng.random((d,d))<edge_prob).astype(int)*np.tril(np.ones((d,d),int),-1)
        if graph is not None:self.a=np.asarray(graph,int)
        self.b=self.a*rng.uniform(.18,.55,(d,d))*rng.choice([-1,1],(d,d))
        self.scale=rng.uniform(.82,1.28,(2,d))
        self.sign=rng.choice([-1,1],(2,d))
        self.nuisance_load=rng.uniform(.18,.32,(2,d))
    def sample(self,n,split,regime='control',targets=(),compliance=.65,strength=2.0,
               mask_rate=0.,missing='mcar',corr=.50,nuisance=.25,seed_extra=0):
        assert split in {'train','anchor','validation','calibration','support','query','stress','real_placeholder'}
        assert 0<=compliance<=1 and 0<=mask_rate<1 and -0.90<=corr<=.95
        n=int(n);d=self.d; targets=tuple(int(t) for t in targets)
        rng=np.random.default_rng(derived_seed(self.seed,split,regime,targets,n,compliance,strength,mask_rate,missing,corr,nuisance,seed_extra))
        s=np.zeros((n,d),int);e=rng.normal(size=(n,d))
        for t in targets:
            assert 0<=t<d
            s[:,t]=(rng.random(n)<compliance)
            sign=1 if (t+self.seed)%3 else -1
            e[:,t]+=s[:,t]*sign*(strength+rng.normal(0,.25,n))
        z=np.zeros_like(e)
        for j in range(d):
            p=np.flatnonzero(self.a[j]); h=z[:,p]@self.b[j,p] if len(p) else np.zeros(n)
            z[:,j]=e[:,j]+h+.25*np.tanh(1.5*h)
        shared=rng.normal(size=(n,d))
        x=np.empty((n,2,d))
        for v in range(2):
            # Known channel-to-node correspondence; nonlinear sensory distortions and nuisance remain.
            sensor=self.sign[v]*self.scale[v]*z+.10*np.tanh(1.2*z)
            noise=.16*(np.sqrt(abs(corr))*shared + np.sqrt(1-abs(corr))*rng.normal(size=(n,d)))
            if corr<0 and v==1:noise=-.16*np.sqrt(abs(corr))*shared+.16*np.sqrt(1-abs(corr))*rng.normal(size=(n,d))
            global_nuis=rng.normal(size=(n,1))*nuisance
            x[:,v,:]=sensor+self.nuisance_load[v]*global_nuis+noise
        m=rng.random((n,2))>=mask_rate
        if missing=='mar':
            t=1/(1+np.exp(-np.clip(x[:,:,0],-8,8)))
            m=rng.random((n,2))>(np.clip(mask_rate*(.3+1.4*t),0,.95))
        elif missing=='mnar':
            t=1/(1+np.exp(-np.clip(z[:,0],-8,8)))
            m=rng.random((n,2))>(np.clip(mask_rate*(.3+1.4*t[:,None]),0,.95))
        elif missing!='mcar':raise ValueError('missing must be mcar/mar/mnar')
        # Keep at least one measured source. Record conditioning as a limitation.
        neither=np.flatnonzero(~m.any(axis=1));m[neither,rng.integers(0,2,len(neither))]=True
        ids=np.asarray([f'w{self.seed}|{split}|{regime}|{seed_extra}|{i}' for i in range(n)])
        return Obs(x,m,ids,split,regime),Truth(s,z,targets,self.a.copy())

def validate_graph(a,d):
    a=np.asarray(a,int)
    assert a.shape==(d,d) and np.isin(a,[0,1]).all()
    assert not np.any(np.diag(a)), 'Self loops'
    assert not np.any(np.triu(a,0)), 'Only pre-registered node order DAGs are supported'
    return a

def graph_edit(a,seed,edits=1,kind='mixed'):
    b=np.asarray(a).copy();d=len(b)
    rng=np.random.default_rng(derived_seed(seed,'graphedit',edits,kind))
    candidates=[(i,j) for i in range(1,d) for j in range(i)]
    if kind=='add':candidates=[x for x in candidates if b[x]==0]
    if kind=='delete':candidates=[x for x in candidates if b[x]==1]
    rng.shuffle(candidates)
    for i,j in candidates[:min(int(edits),len(candidates))]:b[i,j]=1-b[i,j]
    return b

class ResidualModel:
    def __init__(self,graph,lambda_=3.0,variance_floor=.10,shrink=.20):
        self.graph=np.asarray(graph,int);self.d=len(graph)
        validate_graph(self.graph,self.d)
        self.lambda_=float(lambda_);self.variance_floor=float(variance_floor);self.shrink=float(shrink)
    @staticmethod
    def features(x,parents):
        if not len(parents):return np.ones((len(x),1))
        v=x[:,parents]
        return np.column_stack([v,v*v,np.ones(len(v))])
    def fit(self,control):
        assert isinstance(control,Obs) and control.split=='train', 'CONTROL TRAIN only'
        self.regs={};self.mu=np.zeros((2,self.d));self.sd=np.ones((2,self.d))
        for v in range(2):
            rows=control.m[:,v]
            assert rows.sum()>=max(20,self.d*3)
            for j in range(self.d):
                parents=np.flatnonzero(self.graph[j])
                xx=self.features(control.x[rows,v,:],parents)
                model=Ridge(alpha=self.lambda_,fit_intercept=False).fit(xx,control.x[rows,v,j])
                rr=control.x[rows,v,j]-model.predict(xx)
                self.regs[v,j]=(parents,model)
                self.mu[v,j]=rr.mean()
                self.sd[v,j]=max(float(rr.std()),self.variance_floor)
        res=self.transform(control)
        self.null_mean=np.zeros((self.d,2));self.cov=np.empty((self.d,2,2))
        for j in range(self.d):
            rr=res[:, :,j];ok=control.m.all(axis=1)
            assert ok.sum()>20
            c=np.cov(rr[ok].T)
            self.cov[j]=(1-self.shrink)*c+self.shrink*np.diag(np.diag(c))+np.eye(2)*.10
        return self
    def transform(self,obs):
        assert isinstance(obs,Obs) and obs.x.shape[2]==self.d
        out=np.empty_like(obs.x)
        for v in range(2):
            for j in range(self.d):
                p,reg=self.regs[v,j]
                out[:,v,j]=(obs.x[:,v,j]-reg.predict(self.features(obs.x[:,v,:],p))-self.mu[v,j])/self.sd[v,j]
        return out
    def anchor_fit(self,anchors):
        assert anchors and all(isinstance(a,Obs) and a.split=='anchor' for a in anchors)
        # Hidden-target anchor identity matching: anchors are selected from residual shifts only.
        shifts=np.empty((len(anchors),self.d))
        for ai,obs in enumerate(anchors):
            r=self.transform(obs)
            shifts[ai]=np.array([abs(np.nanmean(r[obs.m[:,0],0,j]))+abs(np.nanmean(r[obs.m[:,1],1,j])) for j in range(self.d)])
        row,col=linear_sum_assignment(-shifts)
        mapping={int(j):int(i) for i,j in zip(row,col)}
        self.anchor_assignment=mapping
        self.anchor_shift=shifts
        self.alt_delta=np.zeros((self.d,2))
        for j,ai in mapping.items():
            r=self.transform(anchors[ai])
            for v in range(2):
                vals=r[anchors[ai].m[:,v],v,j]
                self.alt_delta[j,v]=np.clip(vals.mean() if len(vals) else 0,-5,5)
        self.alt_delta=np.where(abs(self.alt_delta)<.60,np.where(self.alt_delta>=0,.60,-.60),self.alt_delta)
        return self
    def fit_weak_logistic(self,control,anchors):
        # Strong weakly supervised baseline: anchor environment membership is available,
        # but sample-specific compliance/support and true anchor targets are not.
        def feats(o):
            flat=o.x.copy();flat[:,0,:]*=o.m[:,0,None];flat[:,1,:]*=o.m[:,1,None]
            return np.column_stack([flat.reshape(len(o.x),-1),o.m.astype(float)])
        self.weak_models=[]
        for j in range(self.d):
            idx=self.anchor_assignment[j]
            xx=np.vstack([feats(control),feats(anchors[idx])]);yy=np.r_[np.zeros(len(control.x)),np.ones(len(anchors[idx].x))]
            cls=LogisticRegression(max_iter=400,class_weight='balanced',C=.2,random_state=0).fit(xx,yy)
            self.weak_models.append(cls)
        return self
    def fusion_features(self,obs,j):
        r=self.transform(obs)
        z0=r[:,0,j]*obs.m[:,0];z1=r[:,1,j]*obs.m[:,1]
        llr=self.score(obs,'joint')[:,j]
        return np.column_stack([z0,z1,np.abs(z0),np.abs(z1),z0*z1,z0*z0,z1*z1,llr,obs.m.astype(float)])
    def fit_fusion_head(self,control,anchors):
        # Proposed multiview graph-residual fusion with learned cross-view interactions.
        # Weak supervision is ONLY control-vs-anchor regime membership, NOT oracle support.
        self.fusion_heads=[]
        for j in range(self.d):
            ai=self.anchor_assignment[j]
            xx=np.vstack([self.fusion_features(control,j),self.fusion_features(anchors[ai],j)])
            yy=np.r_[np.zeros(len(control.x)),np.ones(len(anchors[ai].x))]
            head=LogisticRegression(max_iter=400,C=.2,class_weight='balanced',random_state=0).fit(xx,yy)
            self.fusion_heads.append(head)
        return self
    def fusion_score(self,obs):
        return np.column_stack([h.decision_function(self.fusion_features(obs,j)) for j,h in enumerate(self.fusion_heads)])
    def weak_score(self,obs):
        flat=obs.x.copy();flat[:,0,:]*=obs.m[:,0,None];flat[:,1,:]*=obs.m[:,1,None]
        xx=np.column_stack([flat.reshape(len(obs.x),-1),obs.m.astype(float)])
        return np.column_stack([cls.decision_function(xx) for cls in self.weak_models])
    def adapt_on_unlabeled_support(self,support,blend=.40):
        # New regimes: use *only* disjoint unlabeled support IDs, never query samples.
        assert isinstance(support,Obs) and support.split=='support'
        if not hasattr(self,'alt_delta'):raise RuntimeError('Fit anchors before adaptation')
        import copy
        m=copy.deepcopy(self);r=m.transform(support)
        for j in range(self.d):
            for v in range(2):
                observed=r[support.m[:,v],v,j]
                if len(observed)>0:
                    empirical=np.clip(float(np.mean(observed)),-5,5)
                    # Conservative update; effective shrinkage increases on small support.
                    weight=blend*len(observed)/(len(observed)+32)
                    m.alt_delta[j,v]=(1-weight)*self.alt_delta[j,v]+weight*empirical
        return m
    def score(self,obs,kind='joint'):
        assert isinstance(obs,Obs)
        r=self.transform(obs)
        n=len(obs.x);scores=np.zeros((n,self.d))
        for j in range(self.d):
            for signature in [(1,0),(0,1),(1,1)]:
                idx=np.flatnonzero((obs.m[:,0]==bool(signature[0])) & (obs.m[:,1]==bool(signature[1])))
                if not len(idx):continue
                vi=np.flatnonzero(signature)
                if kind=='view0' and 0 not in vi:continue
                if kind=='view1' and 1 not in vi:continue
                if kind=='view0':vi=np.array([0])
                if kind=='view1':vi=np.array([1])
                vec=r[idx][:,vi,j]
                if vec.ndim==1:vec=vec[:,None]
                cov=self.cov[j][np.ix_(vi,vi)].copy()
                if kind in {'independent','diagonal'}:cov=np.diag(np.diag(cov))
                if kind=='raw':
                    scores[idx,j]=(vec**2).sum(axis=1)
                    continue
                delta=self.alt_delta[j,vi]
                if kind=='no_anchor':delta=np.full(len(vi),1.0)
                alt_cov=cov+np.eye(len(vi))*1.7
                def lpdf(a,mean,c):
                    _,ld=np.linalg.slogdet(c)
                    v=a-mean
                    sol=np.linalg.solve(c,v.T).T
                    return -.5*(np.sum(v*sol,axis=1)+ld+len(mean)*np.log(2*np.pi))
                p0=lpdf(vec,np.zeros(len(vi)),cov)
                p1=logsumexp(np.column_stack([lpdf(vec,delta,alt_cov),lpdf(vec,-delta,alt_cov)]),axis=1)-np.log(2)
                scores[idx,j]=p1-p0
        if kind=='view0':
            scores[~obs.m[:,0],:]=np.nan
        if kind=='view1':
            scores[~obs.m[:,1],:]=np.nan
        return scores

def scores_metrics(scores,truth,obs,kind='joint'):
    y=np.asarray(truth.s,int); p=np.asarray(scores,float)
    assert y.shape==p.shape and len(obs.x)==len(y)
    valid=np.isfinite(p)
    if valid.sum()==0:return {'auprc':np.nan,'auroc':np.nan,'ira':np.nan,'binary_auprc':np.nan,'prevalence':np.nan,'macro_auprc':np.nan}
    yi=y[valid];pi=p[valid]
    ap=average_precision_score(yi,pi) if 0<yi.sum()<len(yi) else np.nan
    auc=roc_auc_score(yi,pi) if len(np.unique(yi))==2 else np.nan
    macros=[]
    for j in range(y.shape[1]):
        ok=valid[:,j]
        if ok.sum() and 0<y[ok,j].sum()<ok.sum():macros.append(average_precision_score(y[ok,j],p[ok,j]))
    full=np.where(valid,p,-np.inf); eligible=(y.sum(axis=1)>0)&valid.any(axis=1)
    winners=np.argmax(full[eligible],axis=1)
    ira=np.mean(y[eligible,winners]>0) if eligible.any() else np.nan
    any_p=np.max(full,axis=1);any_y=y.max(axis=1);good=np.isfinite(any_p)
    b_ap=average_precision_score(any_y[good],any_p[good]) if good.any() and len(np.unique(any_y[good]))==2 else np.nan
    return dict(auprc=float(ap),auroc=float(auc),ira=float(ira),binary_auprc=float(b_ap),prevalence=float(yi.mean()),macro_auprc=float(np.mean(macros)) if macros else np.nan,n_valid=int(valid.sum()))

def make_protocol(seed=11,d=8,n_train=600,n_anchor=180,n_val=150,n_cal=200,n_support=64,n_query=350,
                  effect=2.0,compliance=.65,targets=None,mask_rate=0.,missing='mcar',corr=.50,nuisance=.25,
                  wrong_edges=0,graph_kind='mixed',edge_prob=.24):
    world=World(seed,d,edge_prob=edge_prob)
    if targets is None:targets=tuple(sorted({d-1, d//2}))
    train,ttrain=world.sample(n_train,'train','control',corr=corr,nuisance=nuisance)
    anchors=[world.sample(n_anchor,'anchor',f'a{j}',targets=(j,),compliance=.85,strength=effect,corr=corr,nuisance=nuisance)[0] for j in range(d)]
    val,_=world.sample(n_val,'validation','control',corr=corr,nuisance=nuisance)
    cal,tcal=world.sample(n_cal,'calibration','control',corr=corr,nuisance=nuisance)
    support,ts=world.sample(n_support,'support','target',targets=targets,compliance=compliance,strength=effect,mask_rate=mask_rate,missing=missing,corr=corr,nuisance=nuisance)
    query,tq=world.sample(n_query,'query','target',targets=targets,compliance=compliance,strength=effect,mask_rate=mask_rate,missing=missing,corr=corr,nuisance=nuisance)
    # A held-out 50/50 control+intervention query mixture; prevents misleading high-prevalence binary scores.
    ctrl,tctrl=world.sample(n_query,'query','control',targets=(),compliance=0,strength=effect,mask_rate=mask_rate,missing=missing,corr=corr,nuisance=nuisance,seed_extra=77)
    # Same query group, distinct obs IDs; concatenate only for scoring after model is frozen.
    mix=Obs(np.concatenate([query.x,ctrl.x]),np.concatenate([query.m,ctrl.m]),np.concatenate([query.ids,ctrl.ids]),'query','mixture')
    yt=Truth(np.concatenate([tq.s,tctrl.s]),np.concatenate([tq.z,tctrl.z]),targets,world.a.copy())
    assert_disjoint(train,*anchors,val,cal,support,mix)
    supplied=graph_edit(world.a,seed,wrong_edges,graph_kind) if wrong_edges else world.a.copy()
    return dict(world=world,train=train,anchors=anchors,val=val,cal=cal,support=support,query=mix,truth=yt,caltruth=tcal,supporttruth=ts,graph=supplied,actual_graph=world.a.copy())

def fit_protocol(p,graph=None):
    a=p['graph'] if graph is None else graph
    model=ResidualModel(a).fit(p['train']).anchor_fit(p['anchors'])
    return model

def predict_methods(p,methods=('fuse_anchor','joint','independent','view0','view1','raw','no_anchor','weak_logistic'),graph=None):
    mdl=fit_protocol(p,graph)
    preds={}
    for method in methods:
        if method=='fuse_anchor':
            mdl.fit_fusion_head(p['train'],p['anchors'])
            preds[method]=mdl.fusion_score(p['query'])
        elif method=='weak_logistic':
            mdl.fit_weak_logistic(p['train'],p['anchors'])
            preds[method]=mdl.weak_score(p['query'])
        elif method=='no_graph':
            preds[method]=fit_protocol(p,np.zeros_like(p['graph'])).score(p['query'],'joint')
        else:preds[method]=mdl.score(p['query'],method)
    return mdl,preds

def experiment(seed=11,methods=('fuse_anchor','joint','independent','view0','view1','raw','no_anchor','weak_logistic','no_graph'), **kwargs):
    p=make_protocol(seed=seed,**kwargs)
    t0=time.monotonic(); model,preds=predict_methods(p,methods)
    rows=[];cases=[]
    for meth,score in preds.items():
        row=dict(seed=seed,method=meth,d=p['world'].d,elapsed_s=round(time.monotonic()-t0,3),**scores_metrics(score,p['truth'],p['query']))
        rows.append(row)
        for i,sid in enumerate(p['query'].ids):
            for j in range(p['world'].d):
                if np.isfinite(score[i,j]):cases.append(dict(seed=seed,method=meth,sample_id=sid,split='query',mechanism=j,score=float(score[i,j]),y=int(p['truth'].s[i,j]),source0_available=int(p['query'].m[i,0]),source1_available=int(p['query'].m[i,1])))
    return pd.DataFrame(rows),pd.DataFrame(cases),p,model

def conformal_p(cal_scores,query_scores):
    cal=np.asarray(cal_scores,float); q=np.asarray(query_scores,float)
    assert cal.ndim==2 and q.ndim==2 and cal.shape[1]==q.shape[1]
    return np.column_stack([(1+(cal[:,j,None]>=q[None,:,j]).sum(axis=0))/(len(cal)+1) for j in range(cal.shape[1])])

def graph_weights(p,graphs,penalty=.03):
    # Fit graph candidates only on train controls; weight with independent validation controls.
    losses=[];models=[]
    for g in graphs:
        m=ResidualModel(g).fit(p['train']).anchor_fit(p['anchors'])
        r=m.transform(p['val'])
        # Penalized held-out Gaussian residual variance and deviation from expert prior.
        loss=0.
        for j in range(m.d):
            v=r[:,:,j]
            c=m.cov[j]
            _,ld=np.linalg.slogdet(c)
            loss+= float(ld+np.mean(np.sum(v*np.linalg.solve(c,v.T).T,axis=1)))
        loss/=m.d
        loss+=penalty*np.count_nonzero(g!=p['graph'])
        losses.append(loss);models.append(m)
    losses=np.asarray(losses,float);weights=np.exp(-np.clip(losses-losses.min(),0,80));weights/=weights.sum()
    return weights,models,np.asarray(losses)

def split_control_fpr(model,cal,query_control,alpha=.05):
    s_cal=model.score(cal);s_q=model.score(query_control)
    p=conformal_p(s_cal,s_q)
    return float((p.min(axis=1)<=alpha/model.d).mean())

def save_table(df,out,name):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/name;df.to_csv(path,index=False);return path

def write_manifest(out,config,files=()):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    artifact={"schema":"micore-fuse-v3", "version":VERSION,"configuration":config,"python":platform.python_version(),"numpy":np.__version__,"timestamp_utc":pd.Timestamp.now(tz='UTC').isoformat(),"files":{}}
    for f in files:
        p=Path(f)
        if p.exists():artifact['files'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(artifact,indent=2,default=str))
    return artifact
