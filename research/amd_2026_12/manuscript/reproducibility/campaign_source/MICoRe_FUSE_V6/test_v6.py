import numpy as np, torch, tempfile, time
from pathlib import Path
import v6, v5
torch.set_num_threads(1)
torch.manual_seed(9)
dev=torch.device('cpu');deadline=time.monotonic()+240
B,T,D=2,4,52
x=torch.randn(B,35,D);free=torch.tensor(v5.free_mask(8))[None].expand(B,-1)
w,m,last,age,seen=v6.drift_masks(x,free,True)
assert w.shape==(2,4,20,52) and m.shape==w.shape
for cls in [v6.NoCache,v6.NoRec]:
    model=cls('tcn','memory').eval()
    with torch.no_grad():
        seq=model.sequence(w,m,last,age,seen)[0];h=torch.zeros(B,model.width);out=[]
        for t in range(T):
            o,h=model.step(w[:,t],m[:,t],h,last[:,t],age[:,t],seen[:,t]);out.append(o[0])
        assert torch.allclose(seq,torch.stack(out,1),atol=2e-5)
        if cls==v6.NoCache:
            alt=model.sequence(w,m,last+100,age*0,~seen)[0];assert torch.allclose(seq,alt)
    # real backward/training, not just inference
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);v5.train_hybrid(model,x.numpy(),np.array([[0,1,1,1],[0,2,2,2]]),8,'memory',11,1,dev,deadline,p)
        assert (p/'model.pt').is_file()
a=v5.Hybrid('tcn','memory').eval();b=v5.Hybrid('tcn','memory').eval()
r=v6.Route(a,b,v5.free_mask(8),.3).eval()
arr=x.numpy();y=np.array([1,2]);g=np.array([1,2])
with torch.no_grad():
    h=torch.zeros(B,r.width)
    o,_=r.step(w[:,0],m[:,0],h,last[:,0],age[:,0],seen[:,0])
    z=w[:,0].clone();z[~m[:,0]]+=999
    o2,_=r.step(z,m[:,0],h,last[:,0],age[:,0],seen[:,0])
    assert torch.allclose(o[0],o2[0],atol=1e-6)
    pp,cost,act=v5.replay(r,arr,y,v5.free_mask(8),2,'entropy','uniform','clean',11,dev,deadline)
    assert np.all(cost[:,-1]==2)
    altered=arr.copy();altered[:,30:]+=50
    p2,_,_=v5.replay(r,altered,y,v5.free_mask(8),2,'entropy','uniform','clean',11,dev,deadline)
    assert np.allclose(pp[:,:3],p2[:,:3],atol=1e-6)
for rec in [True,False]:
    q=v6.Physical(6,3,np.eye(6),rec)
    xx=np.random.default_rng(5).normal(size=(9,20,6)).astype('float32')
    yy=np.arange(9)%3;fm=np.arange(6)<2
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);v6.physical_train(q,xx,yy,fm,11,1,dev,deadline,p,True,True)
        assert (p/'model.pt').is_file()
    for pol in ['fixed','random','sensitivity']:
        met,tr=v6.physical_eval(q,xx,yy,np.arange(9),fm,2,pol,'clean',11,dev,deadline)
        assert met['cost']==2 and np.isfinite(met['accuracy'])
    with torch.no_grad():
        xa=torch.from_numpy(xx);xb=xa.clone();xb[:,10:]+=100
        a0,*_=v6.physical_forward(q,xa,fm,2,'sensitivity')
        a1,*_=v6.physical_forward(q,xb,fm,2,'sensitivity')
        assert torch.allclose(a0[:,:2],a1[:,:2],atol=1e-6)
        # Zero purchases: perturb all hidden sensors without affecting any class prediction.
        xb=xa.clone();xb[:,:,~fm]+=100
        a0,*_=v6.physical_forward(q,xa,fm)
        a1,*_=v6.physical_forward(q,xb,fm)
        assert torch.allclose(a0,a1,atol=1e-6)
with tempfile.TemporaryDirectory() as td:
    p=Path(td);m0=v5.Hybrid('transformer','memory')
    v5.train_hybrid(m0,x.numpy(),np.array([[0,1,1,1],[0,2,2,2]]),52,'full',11,1,dev,deadline,p)
    assert (p/'model.pt').is_file()
with tempfile.TemporaryDirectory() as td:
    p=Path(td);m0=v5.Hybrid('tcn','memory')
    v5.train_masks=v6.drift_masks
    try:v5.train_hybrid(m0,x.numpy(),np.array([[0,1,1,1],[0,2,2,2]]),8,'robust',11,1,dev,deadline,p)
    finally:v5.train_masks=v6.ORIGINAL_MASK
    assert (p/'model.pt').is_file()
print('PASS: matched cache/reset ablations, training, drift masks, router causal hidden-value invariance, exact budgets, physical class-balanced training and causal replay')
