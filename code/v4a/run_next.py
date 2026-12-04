"""MICoRe-FUSE: new POST-V3 development experiments.
Do not label exploratory results as frozen confirmation. The original core is copied unchanged.
"""
from __future__ import annotations
import argparse, json, os, sys, platform, time, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'core'))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from micore_fuse_v3 import (Obs, ResidualModel, World, make_protocol, fit_protocol,
    scores_metrics, graph_edit, conformal_p, assert_disjoint)

DEV_NEW = [2003,2011,2017,2027,2039,2053,2063,2081,2087,2099]
RESERVED_UNTOUCHED = [4001,4003,4007,4013,4019,4021,4027,4049,4051,4057,4073,4079]
PARAMS = dict(d=8,n_train=1200,n_anchor=400,n_val=400,n_cal=600,n_support=128,n_query=900)
SHORT = dict(d=6,n_train=270,n_anchor=95,n_val=95,n_cal=125,n_support=32,n_query=140)

def cfg(mode):
    if mode=='SMOKE': return SHORT.copy(), DEV_NEW[:1]
    return PARAMS.copy(),DEV_NEW[:]

def save(df,out,name):
    out.mkdir(parents=True,exist_ok=True)
    path=out/name
    df.to_csv(path,index=False)
    return df

def paper_plot(df,x,y,hue,output,title=None):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8.5,4.8))
        for h,g in df.groupby(hue,sort=True):
            a=g.groupby(x)[y].agg(['mean','std']).reset_index()
            xx=np.arange(len(a)) if not np.issubdtype(a[x].dtype,np.number) else a[x].to_numpy()
            ax.plot(xx,a['mean'],marker='o',label=str(h))
            if not np.issubdtype(a[x].dtype,np.number):ax.set_xticks(xx,labels=a[x].astype(str),rotation=20)
        ax.set_xlabel(x);ax.set_ylabel(y);ax.set_title(title or y)
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(output,dpi=165);plt.close(fig)
    except Exception as e:
        print('Plot failed, CSV still preserved:',str(e))

def model_info(o):
    return { 'shape': list(o.x.shape),'observed_mask_rate':float((~o.m).mean()) }

def fit_forested_residual(control,graph):
    """Exploratory nonparametric observed-parent residuals; never uses oracle latent Z."""
    model=ResidualModel(graph).fit(control)
    both=control.m.all(axis=1)
    for v in range(2):
        ok=control.m[:,v]
        for j in range(model.d):
            p,_=model.regs[v,j]
            X=model.features(control.x[ok,v,:],p)
            est=ExtraTreesRegressor(n_estimators=65,min_samples_leaf=8,max_features=1.0,
                       random_state=10_000+10*j+v,n_jobs=2).fit(X,control.x[ok,v,j])
            residual=control.x[ok,v,j]-est.predict(X)
            model.regs[v,j]=(p,est)
            model.mu[v,j]=float(residual.mean())
            model.sd[v,j]=max(float(residual.std()),model.variance_floor)
    r=model.transform(control)
    for j in range(model.d):
        cov=np.cov(r[both,:,j].T)
        model.cov[j]=(1-model.shrink)*cov+model.shrink*np.diag(np.diag(cov))+np.eye(2)*.10
    return model

def run22(mode,out):
    """Root-cause leakage stress: unchanged fitted model vs forest residual, with/without parent edge."""
    pp,seeds=cfg(mode);rows=[];ranking=[]
    for seed in seeds:
        p=make_protocol(seed=seed,**pp)
        w=p['world'];outdeg=w.a.sum(axis=0)
        parent=int(np.argmax(outdeg));children=np.flatnonzero(w.a[:,parent])
        if len(children)==0: continue
        source,tru=w.sample(360 if mode=='PAPER' else 100,'stress','ancestor_intervention',targets=(parent,),compliance=1,strength=3.5,seed_extra=600)
        control,_=w.sample(500 if mode=='PAPER' else 120,'stress','ancestor_control',targets=(),compliance=0,seed_extra=601)
        for alg in ('ridge','extratrees'):
            for structure in ('correct_graph','parent_edge_deleted'):
                g=w.a.copy()
                if structure=='parent_edge_deleted':g[int(children[0]),parent]=0
                mdl=ResidualModel(g).fit(p['train']) if alg=='ridge' else fit_forested_residual(p['train'],g)
                # no dependence on evaluation truth in training
                r0=np.abs(mdl.transform(control)).max(axis=1)
                r1=np.abs(mdl.transform(source)).max(axis=1)
                cut=np.quantile(r0,.99,axis=0)
                mdl.anchor_fit(p['anchors'])
                pred=mdl.score(source,'joint')
                ranking.append(dict(seed=seed,model=alg,structure=structure,parent=parent,
                                    top1_localization=float(np.mean(np.argmax(pred,axis=1)==parent))))
                for child in children:
                    child=int(child)
                    rows.append(dict(seed=seed,model=alg,structure=structure,parent=parent,child=child,
                        child_directly_intervened=0,child_false_alarm=float(np.mean(r1[:,child]>cut[child])),
                        control_rate=float(np.mean(r0[:,child]>cut[child])),
                        child_outranks_parent=float(np.mean(r1[:,child]>r1[:,parent])),
                        n_stress=len(source.x)))
    res=save(pd.DataFrame(rows),out,'N22_child_leakage.csv')
    save(pd.DataFrame(ranking),out,'N22_parent_ranking.csv')
    save(res.groupby(['model','structure'],as_index=False)[['child_false_alarm','child_outranks_parent']].mean(),out,'N22_summary.csv')
    paper_plot(res,'structure','child_false_alarm','model',out/'N22_leakage.png','False positive child residuals under parent intervention')
    return {'status':'completed_development','seeds':len(seeds),'warning':'True graph used to select a diagnostic intervention and define the deleted edge; never a deployable input.'}

def train_binary(X,y,kind):
    if kind=='logistic':
        return LogisticRegression(max_iter=500,C=.2,class_weight='balanced',random_state=0).fit(X,y)
    if kind=='boosting':
        n0=(y==0).sum(); n1=(y==1).sum()
        weights=np.where(y==0,len(y)/(2*n0),len(y)/(2*n1))
        return HistGradientBoostingClassifier(max_iter=75,max_depth=3,max_leaf_nodes=9,
            learning_rate=.06,l2_regularization=1.0,early_stopping=True,random_state=0).fit(X,y,sample_weight=weights)
    raise ValueError(kind)

def run23(mode,out):
    """Feature-matched fusion ablation with per-split feature caches and no target-label training."""
    pp,seeds=cfg(mode);records=[];pair=[]
    for seed in seeds:
        p=make_protocol(seed=seed,**pp)
        m=fit_protocol(p)
        q=p['query'];n=len(q.x)
        scores={nm:np.zeros((n,m.d)) for nm in ['fusion_original','matched_independent_llr','matched_no_llr','hgb_same_features','hgb_early_raw']}
        # Cache all residuals and joint/independent LLRs once per split. This does not alter any method's features.
        cache={}
        for o in [p['train'],*p['anchors'],q]:
            r=m.transform(o);joint=m.score(o,'joint');ind=m.score(o,'independent')
            x=o.x*o.m[:,:,None]
            raw=np.column_stack([x.reshape(len(o.x),-1),o.m.astype(float)])
            cache[id(o)]={'r':r,'joint':joint,'independent':ind,'raw':raw}
        def feat(o,j,kind='joint'):
            data=cache[id(o)];r=data['r'];z0=r[:,0,j]*o.m[:,0];z1=r[:,1,j]*o.m[:,1]
            return np.column_stack([z0,z1,np.abs(z0),np.abs(z1),z0*z1,z0*z0,z1*z1,
                                    data[kind][:,j],o.m.astype(float)])
        for j in range(m.d):
            anc=p['anchors'][m.anchor_assignment[j]]
            y=np.r_[np.zeros(len(p['train'].x)),np.ones(len(anc.x))]
            X=np.vstack([feat(p['train'],j),feat(anc,j)])
            Q=feat(q,j)
            # Reproduce the original method exactly on cached features; no change of optimizer.
            scores['fusion_original'][:,j]=train_binary(X,y,'logistic').decision_function(Q)
            Xi=np.vstack([feat(p['train'],j,'independent'),feat(anc,j,'independent')])
            Qi=feat(q,j,'independent')
            scores['matched_independent_llr'][:,j]=train_binary(Xi,y,'logistic').decision_function(Qi)
            scores['matched_no_llr'][:,j]=train_binary(np.delete(X,7,axis=1),y,'logistic').decision_function(np.delete(Q,7,axis=1))
            scores['hgb_same_features'][:,j]=train_binary(X,y,'boosting').predict_proba(Q)[:,1]
            Xr=np.vstack([cache[id(p['train'])]['raw'],cache[id(anc)]['raw']]);Qr=cache[id(q)]['raw']
            scores['hgb_early_raw'][:,j]=train_binary(Xr,y,'boosting').predict_proba(Qr)[:,1]
        for name,s in scores.items():records.append(dict(seed=seed,method=name,**scores_metrics(s,p['truth'],q)))
        np.savez_compressed(out/f'N23_seed_{seed}_predictions.npz',truth=p['truth'].s,**scores)
        pd.DataFrame([r for r in records if r['seed']==seed]).to_csv(out/f'N23_seed_{seed}_metrics.csv',index=False)
        print('N23 completed seed',seed,'AUPRC',round(records[-5]['auprc'],4),flush=True)
    df=save(pd.DataFrame(records),out,'N23_all_methods.csv')
    wide=df.pivot(index='seed',columns='method',values='auprc')
    for candidate in wide.columns:
        if candidate!='fusion_original':
            diff=wide['fusion_original']-wide[candidate]
            pair.append(dict(comparator=candidate,n_seeds=len(diff),mean_paired_gain=float(diff.mean()),
                             sd_paired_gain=float(diff.std(ddof=1)) if len(diff)>1 else np.nan,
                             paired_t_pvalue=float(ttest_rel(wide['fusion_original'],wide[candidate]).pvalue) if len(diff)>1 else np.nan,
                             n_positive=int((diff>0).sum())))
    save(pd.DataFrame(pair),out,'N23_paired_tests_exploratory.csv')
    save(df.groupby('method',as_index=False)[['auprc','macro_auprc','ira']].mean(),out,'N23_summary.csv')
    paper_plot(df,'method','auprc','method',out/'N23_baselines.png','Mechanism AUPRC across feature-matched baselines')
    return {'status':'completed_development','seeds':len(seeds),
         'note':'Unchanged V3 method reproduced from cached same features. Original N11 frozen study remains untouched.'}

def ancestors(g,j):
    seen=set(); frontier=list(np.flatnonzero(g[j]))
    while frontier:
        a=int(frontier.pop())
        if a in seen:continue
        seen.add(a);frontier.extend(np.flatnonzero(g[a]))
    return sorted(seen)

def run24(mode,out):
    """Anchor matching stress with *genuinely weak/noisy* intervention regimes.
    Matching sees only observations and supplied DAG, never true regime targets.
    """
    pp,seeds=cfg(mode);rows=[]
    conditions=[('standard',.85,2.0,0.,.25),('weak',.45,.65,.35,.65),('severe',.25,.40,.55,1.0)]
    for seed in seeds:
        p=make_protocol(seed=seed,**pp)
        for edge_error in (0,1):
            graph=graph_edit(p['actual_graph'],seed,edge_error,'delete') if edge_error else p['actual_graph']
            m=ResidualModel(graph).fit(p['train'])
            for condition,compliance,strength,mask_rate,nuisance in conditions:
                # IDs unique and the assignment does not see ground-truth mechanism labels.
                anchors=[p['world'].sample(pp['n_anchor'],'anchor',f'noisy_{condition}_{j}',
                         targets=(j,),compliance=compliance,strength=strength,
                         mask_rate=mask_rate,nuisance=nuisance,seed_extra=310+j)[0]
                         for j in range(m.d)]
                shifts=np.empty((len(anchors),m.d))
                for a,o in enumerate(anchors):
                    rr=m.transform(o)
                    shifts[a]=np.array([abs(rr[o.m[:,0],0,j].mean())+abs(rr[o.m[:,1],1,j].mean()) for j in range(m.d)])
                weighted=shifts.copy()
                for j in range(m.d):
                    anc=ancestors(graph,j)
                    if anc:weighted[:,j] -= .4*np.max(shifts[:,anc],axis=1)
                for coverage in (1.0,0.75,0.5):
                    available=np.arange(max(2,int(round(m.d*coverage))))
                    for algorithm,W in (('hungarian',shifts),('topology_penalized',weighted)):
                        rr,cc=linear_sum_assignment(-W[available])
                        chosen_anchor=available[rr]
                        # The evaluation designer knows synthetic anchor a targets mechanism a.
                        # This truth is used only after assignment, never in W or optimization.
                        correct=(chosen_anchor==cc)
                        rows.append(dict(seed=seed,edge_error=edge_error,anchor_condition=condition,
                             anchor_compliance=compliance,anchor_strength=strength,anchor_mask_rate=mask_rate,
                             anchor_nuisance=nuisance,coverage=coverage,algorithm=algorithm,
                             n_anchors=len(available),n_matched=len(cc),matching_precision=float(correct.mean()),
                             recovered_fraction=float(correct.sum()/m.d),
                             objective=float(W[chosen_anchor,cc].sum())))
    df=save(pd.DataFrame(rows),out,'N24_anchor_alignment.csv')
    save(df.groupby(['anchor_condition','algorithm','coverage','edge_error'],as_index=False)
         [['matching_precision','recovered_fraction']].mean(),out,'N24_summary.csv')
    paper_plot(df[df.coverage==1.0],'anchor_condition','recovered_fraction','algorithm',out/'N24_alignment.png',
               'Anchor matching under strong/weak/severe intervention evidence')
    return {'status':'completed_development','seeds':len(seeds),'conditions':[x[0] for x in conditions],
            'warning':'Topological penalty is an experimental heuristic; true anchor identities are evaluation-only.'}

def run25(mode,out):
    """Correlation and conditional missingness mapping; |O|=1 joint and independent coincide algebraically."""
    pp,seeds=cfg(mode)
    if mode=='PAPER':seeds=seeds[:6]
    if mode=='SMOKE': corrs=[.6];miss=[.25]
    else:corrs=[-.5,0,.5,.90];miss=[0.,.30,.65]
    pp.update(n_query=420 if mode=='PAPER' else pp['n_query'],n_train=800 if mode=='PAPER' else pp['n_train'],n_anchor=270 if mode=='PAPER' else pp['n_anchor'])
    rows=[]
    for seed in seeds:
        for correlation in corrs:
            for dropout in miss:
                p=make_protocol(seed=seed,mask_rate=dropout,missing='mcar',corr=correlation,**pp)
                mdl=fit_protocol(p)
                a=mdl.score(p['query'],'joint');b=mdl.score(p['query'],'independent')
                mask=p['query'].m
                one=mask.sum(axis=1)==1
                invariant=float(np.max(np.abs(a[one]-b[one]))) if one.any() else 0.
                assert invariant < 1e-8, f'Single view marginal must coincide: {invariant}'
                for method,s in (('joint',a),('independent',b)):
                    row=dict(seed=seed,corr=correlation,dropout=dropout,method=method,
                        one_view_fraction=float(one.mean()),fully_observed_fraction=float(mask.all(axis=1).mean()),
                        max_one_view_joint_independent_difference=invariant,
                        **scores_metrics(s,p['truth'],p['query']))
                    rows.append(row)
        print('N25 completed seed',seed,flush=True)
    df=save(pd.DataFrame(rows),out,'N25_dependence_dropout.csv')
    wide=df.pivot_table(index=['seed','corr','dropout'],columns='method',values='auprc').reset_index()
    wide['joint_minus_independent']=wide['joint']-wide['independent']
    save(wide,out,'N25_paired_differences.csv')
    paper_plot(wide,'dropout','joint_minus_independent','corr',out/'N25_corr_missingness.png','Dependence benefit by correlation and dropout')
    return {'status':'completed_development','seeds':len(seeds),'grid':{'corr':corrs,'mask_rate':miss},'warning':'Requested dropout differs from achieved dropout because zero-view rows are repaired by the original simulator.'}

def p_max(scores_cal,scores_q):
    a=np.nanmax(scores_cal,axis=1)
    b=np.nanmax(scores_q,axis=1)
    return (1+(a[:,None]>=b[None,:]).sum(axis=0))/(len(a)+1)

def global_bonf(scores_cal,scores_q,alpha):
    ps=conformal_p(scores_cal,scores_q)
    return float(np.mean((ps<=alpha/scores_cal.shape[1]).any(axis=1)))

def shifted(o,shift):
    x=o.x.copy();x[:,0,:]+=shift
    return Obs(x,o.m.copy(),o.ids.copy(),o.split,o.regime+f'_offset_{shift}')

def run26(mode,out):
    """Global-control-null calibration; max-statistic vs Bonferroni under matched/mismatched drift."""
    pp,seeds=cfg(mode);rows=[]
    for seed in seeds:
        p=make_protocol(seed=seed,**pp)
        mdl=fit_protocol(p).fit_fusion_head(p['train'],p['anchors'])
        ctl,_=p['world'].sample(800 if mode=='PAPER' else 160,'stress','no_shift_control',targets=(),compliance=0,seed_extra=801)
        # A different calibration draw: no shared observations with query controls.
        changed_cal,_=p['world'].sample(600 if mode=='PAPER' else 125,'stress','shift_cal',targets=(),compliance=0,seed_extra=802)
        s_unshift_cal=mdl.fusion_score(p['cal']);s_shift_cal=mdl.fusion_score(shifted(changed_cal,.8))
        for label,sc,sq in [('matched_stationary',s_unshift_cal,mdl.fusion_score(ctl)),
                            ('shifted_test_only',s_unshift_cal,mdl.fusion_score(shifted(ctl,.8))),
                            ('shift_matched_recalibrated',s_shift_cal,mdl.fusion_score(shifted(ctl,.8)))]:
            for alpha in (.05,.10):
                rows.append(dict(seed=seed,condition=label,alpha=alpha,method='global_max',
                            fpr=float(np.mean(p_max(sc,sq)<=alpha)),n_query=len(ctl.x),n_cal=len(sc)))
                rows.append(dict(seed=seed,condition=label,alpha=alpha,method='bonferroni',
                            fpr=global_bonf(sc,sq,alpha),n_query=len(ctl.x),n_cal=len(sc)))
    df=save(pd.DataFrame(rows),out,'N26_false_alarm.csv')
    save(df.groupby(['condition','alpha','method'],as_index=False)['fpr'].agg(['mean','std']).reset_index(),out,'N26_summary.csv')
    paper_plot(df[df.alpha==.1],'condition','fpr','method',out/'N26_calibration.png','Global-control false-alarm rates at alpha 0.10')
    return {'status':'completed_development','seeds':len(seeds),'scope':'Only global control-null FPR; not mechanism-specific conditional type-I guarantees.'}

def run27(mode,out):
    """Separate external baseline. DoWhy GCM local conditional anomaly_scores, not Shapley attribution."""
    pp,seeds=cfg(mode)
    pp.update(n_query=130 if mode=='PAPER' else 45,n_train=650 if mode=='PAPER' else 190,
              n_anchor=180 if mode=='PAPER' else 85)
    if mode=='PAPER':seeds=seeds[:3]
    try:
        import networkx as nx
        from dowhy import gcm
        import dowhy
    except ImportError as e:
        (out/'N27_NOT_EXECUTED.txt').write_text(
            'Missing optional DoWhy dependency. Run pip install dowhy, then rerun. '\
            'No external GCM result has been generated.\n'+str(e)+'\n')
        return {'status':'DEPENDENCY_MISSING','dependency':'dowhy','results':0}
    rows=[]
    for seed in seeds:
        p=make_protocol(seed=seed,**pp)
        m=fit_protocol(p)
        reference=m.score(p['query'],'joint')
        rows.append(dict(seed=seed,method='micore_joint',**scores_metrics(reference,p['truth'],p['query'])))
        for view in (0,1):
            graph=nx.DiGraph();graph.add_nodes_from([f'M{j}' for j in range(pp['d'])])
            graph.add_edges_from((f'M{k}',f'M{j}') for j,k in zip(*np.where(p['graph'])))
            mod=gcm.StructuralCausalModel(graph)
            tr=pd.DataFrame(p['train'].x[:,view,:],columns=list(graph.nodes))
            qr=pd.DataFrame(p['query'].x[:,view,:],columns=list(graph.nodes))
            # view availability must be complete for this version of the DoWhy adapter
            assert p['train'].m[:,view].all() and p['query'].m[:,view].all()
            gcm.auto.assign_causal_mechanisms(mod,tr,quality=gcm.auto.AssignmentQuality.GOOD)
            gcm.fit(mod,tr)
            sc=gcm.anomaly_scores(mod,qr,num_samples_conditional=130 if mode=='PAPER' else 35,
                                  num_samples_unconditional=130 if mode=='PAPER' else 35)
            s=np.column_stack([np.asarray(sc[f'M{j}'],float) for j in range(pp['d'])])
            rows.append(dict(seed=seed,method=f'dowhy_gcm_view{view}_conditional_anomaly',**scores_metrics(s,p['truth'],p['query'])))
        print('N27 completed DoWhy seed',seed,flush=True)
    df=save(pd.DataFrame(rows),out,'N27_external_GCM.csv')
    save(df.groupby('method',as_index=False)[['auprc','macro_auprc','ira']].mean(),out,'N27_summary.csv')
    return {'status':'completed_external_baseline','seeds':len(seeds),'dowhy_version':getattr(dowhy,'__version__','unknown'),
            'limitations':'DoWhy local conditional anomaly scores, not complete Shapley root cause attribution; single-view baselines and no missing views.'}

def run30(mode,out):
    """Novel candidate: graph-conditioned ancestor-anchor hard-negative weak supervision.
    Does not use oracle node support to train, only previously matched anchor-regime membership.
    """
    pp,seeds=cfg(mode)
    pp['n_query']=220 if mode=='PAPER' else 80
    rows=[];false_alarms=[]
    for seed in seeds:
        p=make_protocol(seed=seed,**pp)
        m=fit_protocol(p).fit_fusion_head(p['train'],p['anchors'])
        w=p['world']; d=w.d
        eval_obs=[];eval_truth=[];source_target=[]
        for target in range(d):
            ob,t=w.sample(pp['n_query'],'query',f'new_direct_mechanism_{target}',
                          targets=(target,),compliance=.70,strength=2.0,seed_extra=961+target)
            eval_obs.append(ob);eval_truth.append(t);source_target.extend([target]*len(ob.x))
        ctl,tc=w.sample(pp['n_query'],'query','all_zero_control',targets=(),compliance=0.,seed_extra=980)
        eval_obs.append(ctl);eval_truth.append(tc);source_target.extend([-1]*len(ctl.x))
        q=Obs(np.concatenate([o.x for o in eval_obs]),np.concatenate([o.m for o in eval_obs]),
              np.concatenate([o.ids for o in eval_obs]),'query','mechanism_diverse')
        from micore_fuse_v3 import Truth
        t=Truth(np.concatenate([x.s for x in eval_truth]),np.concatenate([x.z for x in eval_truth]),tuple(range(d)),w.a.copy())
        assert_disjoint(p['train'],*p['anchors'],p['val'],p['cal'],p['support'],q)
        scores={nm:np.zeros((len(q.x),d)) for nm in ['v3_fusion','ancestor_hardneg_joint','ancestor_hardneg_independent','ancestor_hardneg_no_llr','all_other_anchors_negative']}
        scores['v3_fusion']=m.fusion_score(q)
        qjoint=m.score(q,'joint');qind=m.score(q,'independent')
        controls=m.fusion_features(p['train'],0) # cached calls not required for correctness
        del controls
        for j in range(d):
            ai=m.anchor_assignment[j]
            anc=ancestors(p['graph'],j)
            neg_ancestor_anchor_ids=[m.anchor_assignment[a] for a in anc if a in m.anchor_assignment and m.anchor_assignment[a]!=ai]
            other_anchor_ids=[i for i in range(d) if i!=ai]
            def train_one(negative_anchor_ids,kind):
                # All labels are weak regime membership. Neither query truth nor compliance is used.
                co=m.fusion_features(p['train'],j)
                pos=m.fusion_features(p['anchors'][ai],j)
                features=[co]+[m.fusion_features(p['anchors'][i],j) for i in negative_anchor_ids]+[pos]
                y=np.r_[np.zeros(sum(len(x) for x in features[:-1])),np.ones(len(pos))]
                X=np.vstack(features)
                Q=m.fusion_features(q,j)
                if kind=='independent':
                    blocks=[p['train']]+[p['anchors'][i] for i in negative_anchor_ids]+[p['anchors'][ai]]
                    X[:,7]=np.concatenate([m.score(o,'independent')[:,j] for o in blocks]);Q[:,7]=qind[:,j]
                if kind=='none':X=np.delete(X,7,axis=1);Q=np.delete(Q,7,axis=1)
                return LogisticRegression(max_iter=500,C=.2,class_weight='balanced',random_state=0).fit(X,y).decision_function(Q)
            scores['ancestor_hardneg_joint'][:,j]=train_one(neg_ancestor_anchor_ids,'joint')
            scores['ancestor_hardneg_independent'][:,j]=train_one(neg_ancestor_anchor_ids,'independent')
            scores['ancestor_hardneg_no_llr'][:,j]=train_one(neg_ancestor_anchor_ids,'none')
            scores['all_other_anchors_negative'][:,j]=train_one(other_anchor_ids,'joint')
        for name,s in scores.items():
            rows.append(dict(seed=seed,method=name,**scores_metrics(s,t,q)))
            # Diagnostic: unperturbed children of actually intervened ancestors should not alarm.
            reference=s[np.asarray(source_target)==-1,:]
            cut=np.quantile(reference,.99,axis=0)
            for child in range(d):
                parents=ancestors(w.a,child)
                if not parents:continue
                eligible=(t.s[:,child]==0)&(t.s[:,parents].sum(axis=1)>0)
                if eligible.sum()<10:continue
                false_alarms.append(dict(seed=seed,method=name,child=child,n=int(eligible.sum()),
                    descendant_alarm_rate=float(np.mean(s[eligible,child]>cut[child]))))
        print('N30 completed seed',seed,flush=True)
    result=save(pd.DataFrame(rows),out,'N30_diverse_mechanism_eval.csv')
    alarms=save(pd.DataFrame(false_alarms),out,'N30_descendant_false_alarms.csv')
    save(result.groupby('method',as_index=False)[['auprc','macro_auprc','ira']].mean(),out,'N30_summary.csv')
    paper_plot(result,'method','auprc','method',out/'N30_weak_anchors.png','Mechanism localization with ancestor-anchor negative controls')
    return {'status':'completed_exploratory_candidate','seeds':len(seeds),
      'note':'Hard negatives are regime-level anchor labels assigned by Hungarian algorithm, never true sample mechanism support.',
      'caution':'This is a developmental new method; do not tune on reserved confirmatory seeds.'}

def read_mapping(root):
    fp=root/'mapping.csv';graph=root/'graph.csv';data=root/'observations.csv'
    if not all(p.exists() for p in (fp,graph,data)):
        raise FileNotFoundError('REAL_DATA_REQUIRED: N28 needs mapping.csv, graph.csv and observations.csv in REAL_DATA_DIR. No synthetic fallback.')
    return pd.read_csv(fp),pd.read_csv(graph,header=None),pd.read_csv(data)

def run28(mode,out,real_data_dir):
    """Strict real-data contract and, only if passed, causal mechanism evaluation on physical datasets."""
    if not real_data_dir:
        (out/'N28_DATA_REQUIRED.txt').write_text('REAL_DATA_REQUIRED: provide real-data folder (mapping.csv, graph.csv, observations.csv); no synthetic substitute. See docs/REAL_DATA_CONTRACT.md\n')
        return {'status':'REAL_DATA_REQUIRED','physical_results':0}
    mapping,graph_df,df=read_mapping(Path(real_data_dir))
    graph=graph_df.to_numpy(dtype=int); d=len(graph)
    assert graph.shape==(d,d) and np.all(np.diag(graph)==0) and np.all(np.triu(graph)==0),'Use topologically ordered, lower-triangular 0/1 causal adjacency.'
    assert len(mapping)==d,'One physical mechanism mapping row per DAG node required'
    assert set(mapping.columns)>=set(['mechanism','view0_column','view1_column','physical_justification'])
    mapping=mapping.sort_values('mechanism');assert mapping.mechanism.tolist()==list(range(d))
    assert all(isinstance(v,str) and len(v.strip())>8 for v in mapping.physical_justification),'Explicit physical mapping justification required.'
    required={'sample_id','run_id','split','regime_id','anchor_id'}
    required.update(mapping.view0_column);required.update(mapping.view1_column)
    assert required<=set(df.columns),f'Missing columns: {required-set(df.columns)}'
    for j in range(d): assert f'y_{j}' in df.columns,'True mechanism labels y_j required; do not infer from fault-regime name.'
    assert df.sample_id.is_unique,'Sample IDs must be unique'
    assert not df.groupby('run_id')['split'].nunique().gt(1).any(),'A physical run cannot span multiple partitions'
    assert set(df['split'])>=set(['train','anchor','validation','calibration','support','query'])
    assert all(df.loc[df.split.isin(['train','validation','calibration']),'regime_id']=='control'), 'Normal splits must be control only'
    assert all((df.filter(regex=r'^y_\d+$').isin([0,1]) | df.filter(regex=r'^y_\d+$').isna()).all()),'Labels must be binary or missing.'
    # Mask entire view only. NaNs for a view require all d channels to be NaN.
    def obs(sub,split):
        n=len(sub);x=np.zeros((n,2,d));mask=np.ones((n,2),bool)
        for v in (0,1):
            cols=mapping[f'view{v}_column'].tolist(); values=sub[cols].to_numpy(dtype=float)
            allmissing=np.isnan(values).all(axis=1);partial=np.isnan(values).any(axis=1)&~allmissing
            assert not partial.any(),'Core V3 does not support partial channel-level missingness within a view.'
            mask[:,v]=~allmissing;x[:,v,:]=np.nan_to_num(values,nan=0.0)
        assert mask.any(axis=1).all(),'No zero-view rows allowed'
        return Obs(x,mask,sub.sample_id.to_numpy(),'anchor' if split=='anchor' else split,'physical')
    train=obs(df[df.split=='train'],'train');cal=obs(df[df.split=='calibration'],'calibration')
    anchor_group=df[df.split=='anchor']
    groups=list(anchor_group.groupby('anchor_id',sort=True))
    assert len(groups)==d,'Original V3 Hungarian requires exactly d distinct single-mechanism anchor regimes. Adapt the method before using fewer.'
    anchors=[obs(g,'anchor') for _,g in groups]
    validation=obs(df[df.split=='validation'],'validation');support=obs(df[df.split=='support'],'support');query=obs(df[df.split=='query'],'query')
    assert_disjoint(train,*anchors,cal,validation,support,query)
    y=df.loc[df.split=='query',[f'y_{j}' for j in range(d)]].to_numpy()
    assert np.isfinite(y).all(),'No missing mechanism ground truth on query: cannot claim mechanism AUPRC'
    assert (y.sum()>0) and (y.sum()<y.size),'Query must contain both positive and negative sample-mechanism entries.'
    from micore_fuse_v3 import Truth
    truthful=Truth(y.astype(int),np.full((len(y),d),np.nan),tuple(),graph.copy())
    model=ResidualModel(graph).fit(train).anchor_fit(anchors).fit_fusion_head(train,anchors)
    sr=model.fusion_score(query)
    scores={'fuse_anchor':sr,'joint':model.score(query,'joint'),'independent':model.score(query,'independent')}
    rows=[]
    for name,s in scores.items():rows.append(dict(method=name,**scores_metrics(s,truthful,query)))
    save(pd.DataFrame(rows),out,'N28_REAL_physical_metrics.csv')
    mapping.to_csv(out/'N28_evidence_pairing_map.csv',index=False)
    return {'status':'REAL_EXPERIMENT_COMPLETED','physical_results':len(rows),'scope':'Mechanism labels are supplied by dataset curators and require independent validation. No causal identifiability claim.'}

def preflight29(out,lock_path):
    """Never touch new lockbox seeds until a hash-pinned method specification is supplied."""
    if not lock_path or not Path(lock_path).exists():
        (out/'N29_LOCK_REQUIRED.txt').write_text('New confirmatory lockbox is NOT executed. Set method_lock.json with candidate code hash, chosen methods, fixed protocol, primary endpoint, analysis plan and date. Do not tune after running.\n')
        return {'status':'NOT_RUN_LOCK_REQUIRED','reserved_seeds_count':len(RESERVED_UNTOUCHED),'reserved_seeds_unrun':True}
    lock=json.loads(Path(lock_path).read_text())
    compulsory=['candidate_name','candidate_sha256','protocol_sha256','primary_endpoint','analysis_plan','frozen_before_run']
    assert all(lock.get(k) for k in compulsory),'Missing lock metadata'
    assert lock['primary_endpoint']=='auprc','Primary endpoint must be pooled mechanism AUPRC'
    # This contract is deliberately not a benchmark runner, to prevent premature confirmatory testing.
    (out/'N29_READINESS.json').write_text(json.dumps({'status':'LOCK_CHECKED_RUNNER_NOT_IMPLEMENTED','lock':lock,'seeds_count':len(RESERVED_UNTOUCHED)},indent=2))
    return {'status':'LOCK_CHECKED_RUNNER_NOT_IMPLEMENTED','explanation':'Dedicated candidate runner must be implemented and independently audited after development.'}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',required=True,choices=[f'N{x}' for x in range(22,31)])
    parser.add_argument('--mode',default='PAPER',choices=['PAPER','SMOKE'])
    parser.add_argument('--out',default='MICoRe_FUSE_NEXT_RESULTS')
    parser.add_argument('--real-data-dir',default='')
    parser.add_argument('--lock-json',default='')
    args=parser.parse_args()
    out=Path(args.out).resolve()/args.experiment
    out.mkdir(parents=True,exist_ok=True)
    t=time.time()
    core=ROOT/'core'/'micore_fuse_v3.py'
    script=ROOT/'run_next.py'
    table={'N22':lambda:run22(args.mode,out),'N23':lambda:run23(args.mode,out),
           'N24':lambda:run24(args.mode,out),'N25':lambda:run25(args.mode,out),
           'N26':lambda:run26(args.mode,out),'N27':lambda:run27(args.mode,out),
           'N28':lambda:run28(args.mode,out,args.real_data_dir),
           'N29':lambda:preflight29(out,args.lock_json),
           'N30':lambda:run30(args.mode,out)}
    result=table[args.experiment]()
    manifest={'experiment':args.experiment,'mode':args.mode,'protocol_class':'post-review developmental, NOT frozen V3 N11',
              'core_sha256':hashlib.sha256(core.read_bytes()).hexdigest(),
              'runner_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
              'results':result,'elapsed_seconds':round(time.time()-t,3),'python':platform.python_version(),
              'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file() and f.name!='manifest.json'}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    print('COMPLETED',args.experiment,'mode',args.mode,'status',result['status'],'elapsed',manifest['elapsed_seconds'],'seconds',flush=True)
    print('Output',out,flush=True)

if __name__=='__main__':main()
