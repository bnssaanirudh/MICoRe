from pathlib import Path
import nbformat as nbf
p=Path('/mnt/data/MICoRe_FUSE_Q1_Upgrade')
nb=nbf.v4.new_notebook();c=[]
def md(x): c.append(nbf.v4.new_markdown_cell(x))
def code(x):c.append(nbf.v4.new_code_cell(x))
md('''# MICoRe-FUSE — Numerical Smoke Test (NOT publication evidence)

**Purpose:** validate the dependence-aware joint two-source CIR likelihood, missing-source Gaussian marginalization, and exchangeable-control false-alarm scoring using *known synthetic distribution parameters*. No learning of encoders, causal graphs, hidden intervention targets, or novel environments is performed here. This does **not** test the MICoRe-FUSE paper claims and must not be included as a reported experiment.

Self-contained: no datasets, uploads, GPU, credentials or network. Uses NumPy, SciPy, pandas, and scikit-learn. Results are saved locally when run.''')
code('''import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, expit
from scipy.stats import multivariate_normal
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
SEED=20261012
rng=np.random.default_rng(SEED)
print('Numerical reference smoke test; synthetic/known parameters ONLY')''')
md('''## 1. Paired correlated residuals

The two-view residuals share noise; the first has a stronger mechanism response than the second. This is a deliberately illustrative distribution, **not an empirical effect estimate**. We compare a **correct** joint covariance model to a deliberately misspecified independent-view model. Known class-conditional means and covariances are supplied for this unit test, not estimated from hidden intervention labels.''')
code('''pi=.20
cov=np.array([[1.,.82],[.82,1.]])
mu0=np.zeros(2)
mu1=np.array([1.6,.7])
N=12000
y=(rng.random(N)<pi).astype(int)
r=rng.multivariate_normal(mu0,cov,size=N) + y[:,None]*mu1

def mv_posterior(residual, mask, covariance, p=pi):
    residual=np.asarray(residual); mask=np.asarray(mask,bool)
    out=np.empty(len(residual),dtype=float)
    for mask_tuple in {tuple(x) for x in mask.tolist()}:
        sub=np.array(mask_tuple,dtype=bool)
        where=(mask==sub).all(axis=1)
        if not sub.any():
            out[where]=p
            continue
        x=residual[where][:,sub]
        subcov=covariance[np.ix_(sub,sub)]
        lo=multivariate_normal.logpdf(x,mean=mu0[sub],cov=subcov,allow_singular=False)
        l1=multivariate_normal.logpdf(x,mean=mu1[sub],cov=subcov,allow_singular=False)
        out[where]=expit(math.log(p/(1-p))+np.atleast_1d(l1)-np.atleast_1d(lo))
    return out

full=np.ones((N,2),dtype=bool)
p_joint=mv_posterior(r,full,cov)
p_independent=mv_posterior(r,full,np.diag(np.diag(cov)))
summary=[]
for method,pred in [('correct_joint_known_params',p_joint),('independent_wrong_covariance',p_independent)]:
    summary.append({'method':method,'auprc':average_precision_score(y,pred), 'auroc':roc_auc_score(y,pred), 'brier':brier_score_loss(y,pred)})
print(pd.DataFrame(summary).to_string(index=False))
assert brier_score_loss(y,p_joint) < brier_score_loss(y,p_independent),'Expected correct joint likelihood to outperform misspecified independent model on this particular synthetic draw'
assert average_precision_score(y,p_joint) > average_precision_score(y,p_independent), 'This illustrative example was designed so dependence matters for ranking'
print('PASS: joint covariance uses paired residual correlation')''')
md('''## 2. Missing source handled via observed marginal

Randomly hide the second source in 30% of examples; check that the joint likelihood reduces exactly to the corresponding one-dimensional Gaussian likelihood. Missingness is MCAR here.''')
code('''mask=full.copy();mask[rng.random(N)<.30,1]=False
p_missing=mv_posterior(r,mask,cov)
assert np.isfinite(p_missing).all()
assert ((p_missing>=0)&(p_missing<=1)).all()
one=~mask[:,1]
priorlogit=math.log(pi/(1-pi))
direct=expit(priorlogit+mu1[0]*r[one,0]-.5*mu1[0]**2)
assert np.allclose(p_missing[one],direct,rtol=1e-10,atol=1e-10)
print('PASS: missing source marginalization matches analytic 1D posterior')
print('AUPRC among mixed observed/missing sources:',round(average_precision_score(y,p_missing),4))''')
md('''## 3. Control-only conformal null p-values

The following p-values control an **exchangeable global-control null** at a pre-specified alpha using calibration-only controls and a fixed score. They do not guarantee intervention localization, calibration under covariate shift, or per-mechanism false positives within intervened samples.''')
code('''ncal=2500;nnull=6000;alpha=.05
control_cal=rng.multivariate_normal(mu0,cov,size=ncal)
control_test=rng.multivariate_normal(mu0,cov,size=nnull)
mask_cal=np.ones((ncal,2),dtype=bool);mask_test=np.ones((nnull,2),dtype=bool)
cal_scores=mv_posterior(control_cal,mask_cal,cov)
null_scores=mv_posterior(control_test,mask_test,cov)
pvals=(1+(cal_scores[None,:]>=null_scores[:,None]).sum(axis=1))/(ncal+1)
false_alarms=np.mean(pvals<=alpha)
upper=alpha+4*math.sqrt(alpha*(1-alpha)/nnull)
assert false_alarms<=upper,'Control false alarms implausibly high for this seed'
print({'alpha':alpha,'empirical_control_false_alarm':round(float(false_alarms),4),'number_calibration':ncal,'number_null_tests':nnull})
print('PASS: synthetic exchangeable null smoke test; NOT a finite-sample experimental proof')''')
md('''## 4. Local audit files and conclusion

Only numerical unit-test outcomes are written. Names and provenance explicitly prevent confusion with a paper's results.''')
code('''out=Path('micore_fuse_smoke_outputs');out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(summary).to_csv(out/'TOY_ONLY_joint_vs_independent.csv',index=False)
manifest={'kind':'synthetic numerical smoke test, NOT research evidence','seed':SEED,'pi':pi,'noise_correlation':float(cov[0,1]),'N':N,'n_cal':ncal,'n_null':nnull,'alpha':alpha,'null_false_alarm':float(false_alarms),'notes':'known true generative parameters supplied to likelihood; no trainable source encoder or true graph experiment'}
(out/'TOY_ONLY_provenance.json').write_text(json.dumps(manifest,indent=2))
print('Tests completed; outputs:',sorted(str(q) for q in out.iterdir()))''')
nb.cells=c
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
nbf.write(nb,p/'05_MV_CIR_Numerical_Smoke_ONLY.ipynb')
print(len(c),'cells written')
