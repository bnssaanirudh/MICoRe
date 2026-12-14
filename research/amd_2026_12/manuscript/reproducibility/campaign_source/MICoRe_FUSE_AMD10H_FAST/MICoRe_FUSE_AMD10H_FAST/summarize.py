"""Paired grouped bootstrap on saved traces (descriptive; no new certificate)."""
import argparse,pathlib,numpy as np
from prepare import atomic
P=pathlib.Path
def contrast(a,b,seed=19):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        if not (np.array_equal(x['group'],y['group']) and np.array_equal(x['y'],y['y']) and np.array_equal(x['cost'],y['cost'])):raise ValueError('not matched traces')
        d=(x['prob'].argmax(-1)==x['y']).astype(float)-(y['prob'].argmax(-1)==y['y']);g=x['group'];u=np.unique(g);z=np.stack([d[g==i].mean(0) for i in u]);rng=np.random.default_rng(seed);boot=z[rng.integers(len(u),size=(2000,len(u)))].mean(1)
        return {'n_groups':len(u),'mean_group_accuracy_delta':z.mean(0).tolist(),'descriptive_ci95':np.quantile(boot,[.025,.975],axis=0).tolist(),'note':'descriptive numeric-group bootstrap; independence not established; no correction for multiple comparisons'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=P,required=True);a=p.parse_args();out=a.out;r={}
    for d in sorted(out.glob('*_decision_b*')):
        base=P(str(d).replace('_decision_b','_entropy_b'));f=d/'trace.npz';g=base/'trace.npz'
        if f.exists() and g.exists():r[d.name]=contrast(f,g)
    atomic(out/'paired_contrasts.json',r)
if __name__=='__main__':main()
