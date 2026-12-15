import time,tempfile
from pathlib import Path
import numpy as np
import torch
import v5 as q
def main():
    torch.set_num_threads(1);torch.manual_seed(11)
    dev=torch.device('cpu');deadline=time.monotonic()+180
    rng=np.random.default_rng(11)
    for b in [0,1,4,5,10,19]:
        for s in ['early','uniform','pair']:
            n=49;qq=[q.quota(t,n,b,s) for t in range(n)]
            assert sum(qq)==b and qq[0]==0
    x=rng.normal(size=(3,60,52)).astype('float32');xt=torch.tensor(x);m=torch.rand_like(xt)>.5
    w=q.windows(xt);mw=q.windows(m);free=torch.tensor(q.free_mask(33))[None].expand(3,-1)
    last,age,seen=q.prior_memory(w[:,:,-1],mw[:,:,-1],free)
    assert not seen[:,0].any()
    net=q.Hybrid('tcn','base',width=16).eval()
    with torch.no_grad():
        base=net.base(w[:,0],mw[:,0])[0]
        pred=net.step(w[:,0],mw[:,0],torch.zeros(3,16),last[:,0],age[:,0],seen[:,0])[0][0]
        assert torch.equal(base,pred)
        net.variant='memory'
        pred2=net.step(w[:,0],mw[:,0],torch.zeros(3,16),last[:,0],age[:,0],seen[:,0])[0][0]
        assert torch.equal(base,pred2)
        seq=net.sequence(w,mw,last,age,seen)[0];h=torch.zeros(3,16);outputs=[]
        for i in range(w.shape[1]):
            o,h=net.step(w[:,i],mw[:,i],h,last[:,i],age[:,i],seen[:,i]);outputs.append(o[0])
        assert torch.allclose(seq,torch.stack(outputs,1),atol=1e-5)
    yy=np.array([0,1,9])
    def replay(pol,arr=x,b=4,when='pair',stress='clean'):
        return q.replay(net,arr,yy,q.free_mask(33),b,pol,when,stress,11,dev,deadline)
    for pol in ['fixed','random','entropy','decision','twoquery']:
        p,c,a=replay(pol);assert np.isfinite(p).all() and (c[:,-1]==4).all()
        assert np.allclose(p.sum(-1),1,atol=1e-6)
        assert (a[a>=0]>=33).all()
        for row in a:
            for step in row:
                used=step[step>=0];assert len(set(used))==len(used)
    p,c,a=replay('twoquery');xp=x.copy();xp[:,40:]+=500
    pp,cc,aa=replay('twoquery',xp);assert np.array_equal(p[:,:5],pp[:,:5])
    # Alter never purchased channels only; decisions must not change.
    for i in range(len(x)):
        queried=set(a[i][a[i]>=0]);hidden=set(range(33,52))-queried
        xp=x.copy();xp[i,:,list(hidden)]+=1000
        pp,cc,aa=replay('twoquery',xp);assert np.array_equal(a,aa) and np.array_equal(p,pp)
    p0=replay('fixed',b=0,stress='drop30')[0];p1=replay('random',b=0,stress='drop30')[0];assert np.array_equal(p0,p1)
    labels=np.repeat(yy[:,None],w.shape[1],1);labels[:,0]=0
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);q.train_hybrid(net,x,labels,33,'memory',11,1,dev,deadline,p)
        assert (p/'model.pt').exists()
        q.train_hybrid(net,x,labels,33,'robust',11,1,dev,deadline,p)
        assert (p/'epochs.json').exists()
        full=q.Hybrid('tcn','memory',width=16)
        q.train_hybrid(full,x,labels,52,'full',11,1,dev,deadline,p)
    # Physical replay: equal budget and hidden sensor isolation, no object arrays.
    physical=q.c.Model(9,3,'tcn',width=16).eval()
    xx=rng.normal(size=(6,20,9)).astype('float32');ds={'y':np.arange(6)%3,'group':np.arange(6)//2,'classes':['a','b','c']}
    for pol in ['fixed','random','entropy','decision']:
        mm,trace=q.physical_report(physical,ds,xx,4,2,pol,11,dev,deadline)
        assert mm['mean_cost']==2 and trace['actions'].shape==(6,2)
    # Full evaluation/metrics and raw sequence reconstruction.
    mm,tr=q.evaluate(net,x,yy,np.arange(3),33,0,2,'twoquery','pair','clean',11,dev,deadline)
    assert mm['final_cost']==2 and mm['forecast_next_checkpoint']['n_observations']>0
    assert '0.0_1' in mm['revision'] and len(mm['detection_thresholds'])==10
    rr=rng.normal(size=(2,500,52)).astype('float32')
    ww=np.stack([rr[:,e-20:e] for e in q.dense.ENDS],1)
    lab=np.repeat(np.array([0,9])[:,None],len(q.dense.ENDS),1);lab[:,0]=0
    rec,labels=q.reconstruct({'x':ww.reshape(-1,20,52),'group':np.repeat([201,202],len(q.dense.ENDS)),'y':lab.ravel()})
    assert np.array_equal(rec,rr) and np.array_equal(labels,lab)
    trf=q.Hybrid('transformer','memory',width=16).eval()
    with torch.no_grad():
        pr=trf.step(w[:,0],mw[:,0],torch.zeros(3,16),last[:,0],age[:,0],seen[:,0])[0][0]
        assert torch.equal(pr,trf.base(w[:,0],mw[:,0])[0])
    print('PASS: exact backbone identity, memory step/sequence parity, raw-window training, full reference, robust fine-tune, budgets, two-query planning, future and hidden-value invariance, physical replay')
if __name__=='__main__':main()
