import os, sys, json, hashlib, time, traceback, subprocess, platform, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cholesky, solve_triangular
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)); os.replace(tmp,path)
def atomic_npz(path, **arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');
    with open(tmp,'wb') as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
def rng(seed, stream): return np.random.default_rng(np.random.SeedSequence([int(seed),int(stream)]))
def soft(x,t): return np.sign(x)*np.maximum(abs(x)-t,0)
def make_graph(r,d,kind):
    B=np.zeros((d,d))
    for j in range(1,d):
        parents=([j-1] if kind=='chain' else [(j-1)//2] if kind=='tree' else r.choice(j,size=min(j, 4 if kind=='dense' else 2),replace=False))
        for i in parents: B[j,i]=r.uniform(.2,.65)*r.choice([-1,1])
    return B

def simulate(cfg):
    d,v=cfg['d'],cfg['v']; seed=cfg['seed']; r=rng(seed,0); B=make_graph(r,d,cfg['graph']); P=np.linalg.inv(np.eye(d)-B)
    # Given calibrated measurement map; no graph/measurement truth is estimated from query labels.
    H=[]
    for j in range(v):
        h=np.eye(d)
        if cfg['mapping']=='heterogeneous':
            h=np.eye(d)*r.uniform(.7,1.3,d)+r.normal(0,.10,(d,d)); h=h[::2] if j%2 else h[1::2]
        H.append(h)
    H=np.vstack(H); p=len(H); A=H@P; rho=cfg['rho']; C=np.eye(p)*(1-rho)+rho*np.ones((p,p))
    # Sensor shared nuisance plus propagated natural mechanism noise.
    chol=np.linalg.cholesky(C+1e-8*np.eye(p)); Bp=B.copy(); rr=rng(seed,1)
    edges=np.argwhere(abs(Bp)>0); missing=min(len(edges),int(round(cfg['corrupt']*len(edges))))
    if missing:
        for i,j in edges[rr.choice(len(edges),missing,replace=False)]: Bp[i,j]=0
        if cfg.get('corrupt_mode')=='mixed':
            empty=np.argwhere(np.tril(np.ones_like(Bp),-1)*(Bp==0));
            for i,j in empty[rr.choice(len(empty),min(missing,len(empty)),replace=False)]: Bp[i,j]=.35*rr.choice([-1,1])
    Ap=H@np.linalg.inv(np.eye(d)-Bp)
    # candidate graphs are prior-neighborhood edits, not oracle restoration
    candidates=[Ap]
    for _ in range(2):
        b=Bp.copy(); i=int(rr.integers(1,d)); j=int(rr.integers(i)); b[i,j]=0 if b[i,j] else .35*rr.choice([-1,1]); candidates.append(H@np.linalg.inv(np.eye(d)-b))
    def draw(n,stream,kind):
        rr=rng(seed,stream); a=np.zeros((n,d)); regime=np.full(n,-1,int)
        if kind=='anchor':
            regime=np.repeat(np.arange(d),n//d); n=len(regime); a[np.arange(n),regime]=rr.choice([-1.,1.],n)*rr.uniform(2.5,4,n)*(rr.random(n)<cfg['compliance'])
        elif kind=='query':
            for i in range(n//2,n):
                k=min(d,cfg['k']); ids=rr.choice(d,k,replace=False); a[i,ids]=rr.choice([-1.,1.],k)*rr.uniform(2.5,4,k)*(rr.random(k)<cfg['compliance'])
        e=rr.normal(0,.65,(n,d)); noise=rr.normal(size=(n,p))@chol.T*.65
        if cfg['noise']=='heavy': noise*=np.sqrt(3/rr.chisquare(3,n))[:,None]
        if cfg.get('intervention')=='hard':
            # Surgical setting of responding nodes; recover effective additive shock for evaluation.
            active=a!=0; x=np.zeros_like(a); forced=a.copy()
            for j in range(d):
                natural=x@B[j]+e[:,j]; x[:,j]=np.where(active[:,j],forced[:,j],natural); a[:,j]=np.where(active[:,j],x[:,j]-natural,0.)
            y=x@H.T+noise
        else: y=(a+e)@A.T+noise
        if kind=='shift': y+=.9
        # missingness by whole modality; always preserve one source for ordinary masks
        mask=np.ones_like(y,dtype=bool); starts=np.cumsum([0]+[len(h) for h in Hlist])
        if kind in ('query','calmask','shift'):
            for j in range(v):
                prob=np.full(n,cfg['mask'])
                if cfg['missing']=='MAR': prob=np.clip(prob*(.5+1/(1+np.exp(-abs(y[:,0])))),0,.98)
                if cfg['missing']=='MNAR': prob=np.clip(prob*(.5+1/(1+np.exp(-abs(y[:,starts[j]])))),0,.98)
                mask[:,starts[j]:starts[j+1]]=rr.random(n)[:,None]>=prob[:,None]
            bad=~mask.any(1); mask[bad,:starts[1]]=True
        return y,mask,a,regime
    # recover source slices from known maps
    Hlist=[H[j*d:(j+1)*d] for j in range(v)] if cfg['mapping']=='aligned' else [np.empty(((d//2) if j%2==0 else ((d+1)//2),d)) for j in range(v)]
    return dict(d=d,H=H,B=B,Bp=Bp,A=A,Ap=Ap,candidates=candidates, source_sizes=[len(h) for h in Hlist],train=draw(cfg['ntrain'],2,'control'),anchor=draw(cfg['anchor']*d,3,'anchor'),cal=draw(cfg['ncal'],4,'calmask'),query=draw(cfg['nquery'],5,'query'),shift=draw(cfg['ncal'],6,'shift'))

def sparse_scores(Y,M,A,C,lam=1.1,iters=65):
    out=np.zeros((len(Y),A.shape[1])); pats, inv=np.unique(M,axis=0,return_inverse=True)
    for j,mask in enumerate(pats):
        ids=np.flatnonzero(inv==j); idx=np.flatnonzero(mask)
        if not len(idx): continue
        L=cholesky(C[np.ix_(idx,idx)],lower=True); W=solve_triangular(L,A[idx],lower=True); Z=solve_triangular(L,Y[np.ix_(ids,idx)].T,lower=True).T
        gram=W.T@W; step=1/max(np.linalg.norm(gram,2),1e-9); rhs=Z@W; x=np.zeros((len(ids),A.shape[1])); z=x.copy(); t=1.
        for _ in range(iters):
            new=soft(z-step*(z@gram-rhs),step*lam); nt=(1+np.sqrt(1+4*t*t))/2; z=new+(t-1)/nt*(new-x); x=new;t=nt
        out[ids]=x
    return out

def matched_filter(Y,M,A,C):
    out=np.zeros((len(Y),A.shape[1])); pats,inv=np.unique(M,axis=0,return_inverse=True)
    for j,mask in enumerate(pats):
        ids=np.flatnonzero(inv==j); idx=np.flatnonzero(mask)
        if not len(idx): continue
        W=np.linalg.solve(C[np.ix_(idx,idx)],A[idx]); out[ids]=abs(Y[np.ix_(ids,idx)]@W)/np.sqrt(np.maximum((A[idx]*W).sum(0),1e-9))
    return out

def feats(y,m):
    z=np.where(m,y,0); return np.c_[z,abs(z),z*z,m.astype(float)]
def learn_scores(D, Y,M, center,method):
    tr=D['train'][0]-center; an,am,_,reg=D['anchor']; an=an-center
    # matched mask augmentation applied to every weak baseline, using only control/anchor data
    r=rng(999,1); tx=np.vstack([tr,an]); tm=np.ones_like(tx,bool); aug=r.random(tx.shape)>.25; X=np.vstack([feats(tx,tm),feats(tx,aug)]); Z=feats(Y,M)
    labels=np.r_[np.full(len(tr),-1),reg]; labels=np.tile(labels,2); scores=[]
    for i in range(D['d']):
        ids=(labels==-1)|(labels==i); lab=(labels[ids]==i).astype(int)
        if method=='HGB': clf=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,l2_regularization=1,random_state=91)
        else: clf=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=250,class_weight='balanced'))
        clf.fit(X[ids],lab); scores.append(clf.predict_proba(Z)[:,1])
    return np.array(scores).T

def metrics(S,T,cal, B, a=None, threshold=None):
    # pooled per-mechanism endpoint, separate control-null calibration using row maxima
    S=np.asarray(S,float); T=np.asarray(T,bool); n=len(cal); k=int(np.ceil((n+1)*.9)); thresh=float(np.sort(cal.max(1))[min(k-1,n-1)]) if threshold is None else threshold
    pred=S>thresh; ctrl=~T.any(1); downs=np.zeros_like(T); reach=np.linalg.matrix_power(np.eye(len(B))+(B!=0).astype(int),len(B)-1)>0; downs=(T.astype(int)@reach.T.astype(int)>0)&~T
    return dict(ap=float(average_precision_score(T.ravel(),S.ravel())) if T.any() else None,auc=float(roc_auc_score(T.ravel(),S.ravel())) if T.any() and (~T).any() else None, f1=float(f1_score(T.ravel(),pred.ravel(),zero_division=0)), exact=float(np.mean((pred==T).all(1))), control_fpr=float(np.mean(pred[ctrl].any(1))), downstream_fpr=float(pred[downs].mean()) if downs.any() else None,top1=float(T[np.arange(len(T)),S.argmax(1)][~ctrl].mean()) if (~ctrl).any() else None, threshold=thresh,prevalence=float(T.mean()))

def residual_reference(D,Y,M,mu):
    # V3-inspired control-fitted structural residual interaction model, not exact historical V3.
    d=D['d']; v=len(D['source_sizes']); tr=D['train'][0]-mu; an=D['anchor'][0]-mu; reg=D['anchor'][3]
    if any(z!=d for z in D['source_sizes']): return None
    def transform(x,mask):
        x=x.reshape(-1,v,d); mask=mask.reshape(-1,v,d); x=np.where(mask,x,0); res=x.copy(); train=tr.reshape(-1,v,d)
        for i in range(d):
            parents=np.flatnonzero(D['Bp'][i]);
            if len(parents):
                for j in range(v):
                    coef=np.linalg.lstsq(train[:,j,parents],train[:,j,i],rcond=None)[0]; res[:,j,i]-=x[:,j,parents]@coef
        return res,mask
    r0,m0=transform(tr,np.ones_like(tr,bool)); r1,m1=transform(an,np.ones_like(an,bool)); rq,mq=transform(Y,M); scores=[]
    for i in range(d):
        x0=r0[:,:,i]; x1=r1[reg==i,:,i]; cov=LedoitWolf().fit(x0).covariance_+1e-6*np.eye(v)
        def feat(r,m):
            u=np.where(m,r,0); ll=np.zeros(len(u)); pats,inv=np.unique(m,axis=0,return_inverse=True)
            for j,pat in enumerate(pats):
                if not pat.any(): continue
                ids=np.flatnonzero(inv==j); ix=np.flatnonzero(pat); z=u[np.ix_(ids,ix)]; C=cov[np.ix_(ix,ix)]; C1=C+1.7*np.eye(len(ix)); ll[ids]=.5*(np.linalg.slogdet(C)[1]-np.linalg.slogdet(C1)[1]+np.sum(z*(z@np.linalg.inv(C)-z@np.linalg.inv(C1)),axis=1))
            products=[u[:,j]*u[:,k] for j in range(v) for k in range(j)]
            return np.column_stack([u,abs(u),u*u,m,ll]+products)
        xx=np.vstack([x0,x1]); mm=np.ones_like(xx,bool); aug=rng(777,i).random(xx.shape)>.25; lab=np.r_[np.zeros(len(x0)),np.ones(len(x1))]; model=make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',max_iter=250)); model.fit(np.vstack([feat(xx,mm),feat(xx,aug)]),np.tile(lab,2)); scores.append(model.predict_proba(feat(rq[:,:,i],mq[:,:,i]))[:,1])
    return np.array(scores).T

def run_world(cfg, path):
    start=time.monotonic(); D=simulate(cfg); tr=D['train'][0]; mu=tr.mean(0); C=LedoitWolf().fit(tr).covariance_+1e-6*np.eye(tr.shape[1]); A=D['Ap']; Cd=np.diag(np.diag(C)); y,m,a,_=D['query']; c,cm,_,_=D['cal']; sy,sm,_,_=D['shift']; Y=np.vstack([y,c,sy])-mu; M=np.vstack([m,cm,sm]); nq=len(y); nc=len(c); out={}; signed={}
    def add(name,s): out[name]=np.asarray(s,float)
    for name,aa,cc in [('V4_sparse',A,C),('diagonal_sparse',A,Cd),('graph_free_sparse',D['H'],C),('oracle_graph_diagnostic',D['A'],C)]:
        z=sparse_scores(Y,M,aa,cc); signed[name]=z; add(name,abs(z))
    add('joint_matched_filter',matched_filter(Y,M,A,C)); add('independent_matched_filter',matched_filter(Y,M,A,Cd))
    # best source must be selected on development data, so report each source independently
    pos=0
    for j,width in enumerate(D['source_sizes']):
        mask=M.copy(); mask[:,:pos]=False; mask[:,pos+width:]=False; add('source_'+str(j),abs(sparse_scores(Y,mask,A,C))); pos+=width
    for method in ('weak_logistic','HGB'):
        if method=='HGB' and not cfg.get('hgb',False): continue
        add(method,learn_scores(D,Y,M,mu,method))
    ref=residual_reference(D,Y,M,mu)
    if ref is not None: add('V3_inspired_residual',ref)
    cand=np.stack([out['V4_sparse']]+[abs(sparse_scores(Y,M,x,C)) for x in D['candidates'][1:]]); add('graph_robust_lower',cand.min(0)); upper=cand.max(0)
    # constrained symmetric mixture on per-mechanism sparse estimates; learn anchor compliance under fixed alternative scale, diagnostic only
    ar,arm,_,reg=D['anchor']; control=sparse_scores(tr-mu,np.ones_like(tr,bool),A,C); anch=sparse_scores(ar-mu,arm,A,C); base=out['V4_sparse']; post=np.empty_like(base); pis=[]
    from scipy.stats import norm
    for i in range(D['d']):
        sd=max(np.std(control[:,i]),.2); z=anch[reg==i,i]; scale=max(1.5,2*sd); l0=norm.pdf(z,scale=sd)+1e-12; l1=norm.pdf(z,scale=scale)+1e-12; pi=.5
        for _ in range(50): pi=float(np.clip(np.mean(pi*l1/(pi*l1+(1-pi)*l0)),.05,.95))
        pis.append(pi); q=base[:,i]; p0=norm.pdf(q,scale=sd)+1e-12; p1=norm.pdf(q,scale=scale)+1e-12; post[:,i]=pi*p1/(pi*p1+(1-pi)*p0)
    add('mixture_diagnostic',post)
    rows=[]; T=a!=0
    for name,s in out.items():
        met=metrics(s[:nq],T,s[nq:nq+nc],D['B']); met['shift_fpr']=float((s[nq+nc:].max(1)>met['threshold']).mean()); met['method']=name
        if name in signed: met['strength_rmse']=float(np.sqrt(np.mean((signed[name][:nq]-a)**2)))
        rows.append(met)
    low=out['graph_robust_lower'][:nq]; up=upper[:nq]; threshold=next(r['threshold'] for r in rows if r['method']=='V4_sparse'); agree=((low>threshold)==(up>threshold)).all(1); risk=float(np.mean(((low[agree]>threshold)!=T[agree]).any(1))) if agree.any() else None
    # numerical restricted singular value diagnostic, not a proof for all supports
    rr=rng(cfg['seed'],7); W=np.linalg.solve(cholesky(C,lower=True),A); kk=min(2*cfg['k'],D['d']); mins=[0.0 if W.shape[0]<kk else float(np.linalg.svd(W[:,rr.choice(D['d'],kk,replace=False)],compute_uv=False)[-1]) for _ in range(40)]
    atomic_npz(path/'predictions.npz',truth=T,intervention=a,mask=m,graph=D['B'],expert_graph=D['Bp'],A=A,C=C,**{k:v[:nq] for k,v in out.items()},**{'cal_'+k:v[nq:nq+nc] for k,v in out.items()},**{'shift_'+k:v[nq+nc:] for k,v in out.items()}); atomic_json(path/'result.json',dict(config=cfg,rows=rows,selective_coverage=float(agree.mean()),selective_risk=risk,compliance_estimates=pis,restricted_singular_sample_min=min(mins),seconds=time.monotonic()-start,predictions_sha256=sha(path/'predictions.npz')))

def default_cfg(seed, **kwargs):
    c=dict(seed=seed,d=8,v=2,graph='sparse',rho=.5,mask=.2,missing='MCAR',mapping='aligned',compliance=.7,k=1,corrupt=0.,noise='normal',ntrain=900,anchor=100,ncal=500,nquery=1000,hgb=False)
    c.update(kwargs); return c

def synthetic_plan(mode):
    if mode=='SMOKE': return [('smoke',default_cfg(907,d=4,ntrain=120,anchor=20,ncal=100,nquery=100,hgb=True)),('smoke_hetero',default_cfg(908,d=4,v=3,mapping='heterogeneous',mask=.7,missing='MNAR',ntrain=120,anchor=20,ncal=100,nquery=100))]
    plan=[]
    # Fixed configurations: development and confirmatory seeds disjoint. No test-dependent tuning.
    for s in range(41001,41007): plan.append(('development',default_cfg(s,hgb=True)))
    for s in range(51001,51033): plan.append(('primary',default_cfg(s,hgb=True)))
    blocks={'correlation':[{'rho':x} for x in (0.,.25,.5,.75,.9)],'dimension':[{'d':x,'k':max(1,x//8)} for x in (4,8,16,32,64)],'dimension_fixed_k':[{'d':x} for x in (4,8,16,32,64)],'missing':[{'mask':x,'missing':m} for m in ('MCAR','MAR','MNAR') for x in (0.,.3,.5,.7)],'compliance':[{'compliance':x} for x in (.2,.4,.6,.8,1.)],'graph':[{'graph':g,'corrupt':x} for g in ('chain','tree','sparse','dense') for x in (0.,.25,.5)],'modalities':[{'v':v,'mapping':m} for v in (1,2,3,4) for m in ('aligned','heterogeneous')],'multitarget':[{'k':k,'noise':n} for k in (1,2,3) for n in ('normal','heavy')],'hard':[{'intervention':'hard','k':k} for k in (1,2,3)],'mixed_graph':[{'corrupt':x,'corrupt_mode':'mixed'} for x in (.25,.5)]}
    for block,variants in blocks.items():
        for i,kw in enumerate(variants):
            for s in range(61001,61005): plan.append((f'{block}_{i:02d}',default_cfg(s,**kw)))
    return plan

def collect(root):
    rows=[]
    for f in sorted(Path(root).glob('units/*/result.json')):
        try:
            x=json.loads(f.read_text()); p=f.parent/'predictions.npz'
            if not p.exists() or sha(p)!=x['predictions_sha256']: continue
            for row in x['rows']: rows.append(dict(unit=f.parent.name,**x['config'],**row,selective_coverage=x['selective_coverage'],selective_risk=x['selective_risk']))
        except Exception as e: print('Invalid unit',f,e)
    return pd.DataFrame(rows)

def summarize(root):
    df=collect(root)
    if df.empty: return
    p=Path(root)/'summary.csv'; tmp=p.with_suffix('.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,p)
    a=df[df.unit.str.startswith('primary_')]; result={'primary_worlds':int(a.seed.nunique()),'completed_worlds':int(df.unit.nunique()),'comparisons':{}}
    if len(a):
        mat=a.pivot(index='seed',columns='method',values='ap'); r=np.random.default_rng(721)
        for b in ['weak_logistic','HGB','V3_inspired_residual','diagonal_sparse','graph_free_sparse','joint_matched_filter']:
            if b not in mat: continue
            d=(mat.V4_sparse-mat[b]).dropna().to_numpy(); n=len(d)
            if n:
                bs=d[r.integers(n,size=(10000,n))].mean(1); result['comparisons'][b]={'n':n,'mean_delta':float(d.mean()),'world_bootstrap_95':[float(x) for x in np.quantile(bs,[.025,.975])]}
        result['primary_means']=mat.mean().to_dict(); result['primary_confirmatory_complete']=len(mat)==32
    atomic_json(Path(root)/'analysis.json',result)
    print(json.dumps(result,indent=2))

def run_unit(kind,cfg,path):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if kind=='synthetic': run_world(cfg,path)
        elif kind=='external': run_external(cfg,path)
        else: raise ValueError(kind)

def run_external(cfg,path):
    # External DoWhy GCM attribution to a preselected sink; compare on ancestors only.
    # Two equally observed aligned sensors averaged before SCM modelling; no oracle node states.
    import networkx as nx
    from dowhy import gcm
    D=simulate(cfg); d=D['d']; G=nx.DiGraph(); names=[f'x{i}' for i in range(d)]; G.add_nodes_from(names)
    for j,i in np.argwhere(D['Bp']!=0): G.add_edge(names[i],names[j])
    def meanview(y): return pd.DataFrame(y.reshape(-1,cfg['v'],d).mean(1),columns=names)
    tr=meanview(D['train'][0]); y,m,a,_=D['query']; q=meanview(y); target=names[-1]; anc=sorted(nx.ancestors(G,target)|{target}); idx=[names.index(x) for x in anc]; keep=np.r_[np.flatnonzero(~(a!=0).any(1))[:40],np.flatnonzero((a[:,idx]!=0).any(1))[:40]]
    if len(keep)<10: raise RuntimeError('Too few compatible target cases')
    model=gcm.InvertibleStructuralCausalModel(G)
    gcm.auto.assign_causal_mechanisms(model,tr); gcm.fit(model,tr)
    np.random.seed(cfg['seed']); raw=gcm.attribute_anomalies(model,target,q.iloc[keep].reset_index(drop=True),num_distribution_samples=150)
    ss=np.column_stack([np.asarray(raw[x]).reshape(-1) for x in anc]); C=LedoitWolf().fit(tr.to_numpy()).covariance_+1e-6*np.eye(d); yy=q.iloc[keep].to_numpy()-tr.to_numpy().mean(0); aa=D['Ap'].reshape(cfg['v'],d,d).mean(0); base=abs(sparse_scores(yy,np.ones_like(yy,bool),aa,C))[:,idx]; T=a[keep][:,idx]!=0
    if not T.any(): raise RuntimeError('No positive support in external subset')
    atomic_npz(path/'predictions.npz',truth=T,external=ss,V4=base,query_idx=keep)
    atomic_json(path/'result.json',dict(config=cfg,endpoint='sink-ancestor attribution diagnostic, not full support; both methods receive averaged sensor channels and supplied graph',ap_dowhy=float(average_precision_score(T.ravel(),ss.ravel())),ap_v4=float(average_precision_score(T.ravel(),base.ravel())),n=len(keep),ancestors=anc,predictions_sha256=sha(path/'predictions.npz')))

if __name__=='__main__': run_unit(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3])
