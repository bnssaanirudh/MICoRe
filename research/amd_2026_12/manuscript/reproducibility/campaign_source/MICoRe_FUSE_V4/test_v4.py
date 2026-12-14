"""Small deterministic software tests; not scientific data or a full AMD run."""
import tempfile,time
from pathlib import Path
import numpy as np
import torch
import v4 as v
def main():
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng=np.random.default_rng(11);x=rng.normal(size=(8,12,52)).astype('float32');a=rng.normal(size=x.shape).astype('float32')
    y=np.repeat(np.arange(8,dtype='int64')[:,None],12,axis=1);y[:,0]=0;g=np.arange(8)
    d=(x,a,y,g);free=v.MASKS[0];deadline=time.monotonic()+240
    assert len(set(tuple(i) for i in v.MASKS[[0,1,4,5,8,9]]))==6
    assert [v.quota(t,49,1,'early') for t in range(49)].index(1)==1
    for variant in ['local','memory','full']:
        net=v.Net(variant,width=16).to(device).eval()
        xx=torch.tensor(x,device=device);aa=torch.tensor(a,device=device)
        z,m=v.train_masks(xx,aa,variant,True,torch.as_tensor(v.MASKS,device=device))
        with torch.no_grad():
            whole=net(z)[0];h=torch.zeros(len(x),net.width,device=device);pieces=[]
            for t in range(z.shape[1]):
                o,h=net.step(z[:,t],h);pieces.append(o[0])
            assert torch.allclose(whole,torch.stack(pieces,1),atol=2e-5,rtol=2e-5)
        # Only current or past paid measurements can enter the memory.
        full=torch.ones_like(xx,dtype=torch.bool);none=torch.zeros_like(full);one=none.clone();one[:,2,5]=True
        last,age=v.memory(xx,one,none,'memory');assert (last[:,:3,5]==0).all() and torch.allclose(last[:,3,5],xx[:,2,5])
        if variant=='full':
            m,t=v.evaluate(net,d,np.ones(52,bool),0,'fixed','uniform',11,device,deadline);assert m['final_cost']==0;continue
        for policy in ['fixed','random','entropy','decision','lookahead']:
            m,t=v.evaluate(net,d,free,5,policy,'uniform',11,device,deadline)
            assert m['final_cost']==5 and np.isfinite(t['prob']).all()
            assert np.allclose(t['prob'].sum(-1),1,atol=1e-6)
            assert not free[t['actions'][t['actions']>=0]].any()
        for when in ['early','trigger','joint']:
            m,t=v.evaluate(net,d,free,5,'lookahead',when,11,device,deadline)
            assert m['final_cost']<=5
        m,t=v.evaluate(net,d,free,5,'lookahead','uniform',11,device,deadline)
        changed=x.copy();changed[:,8:]+=100;changeda=a.copy();changeda[:,8:]-=100
        _,t2=v.evaluate(net,(changed,changeda,y,g),free,5,'lookahead','uniform',11,device,deadline)
        assert np.array_equal(t['actions'][:,:8],t2['actions'][:,:8])
        assert np.allclose(t['prob'][:,:8],t2['prob'][:,:8],atol=1e-6)
        # Unpurchased hidden values may not affect the model or acquisition choice.
        changed=x.copy();changeda=a.copy()
        for i in range(len(x)):
            for j in range(x.shape[1]):
                hidden=~free.copy();hidden[t['actions'][i,j][t['actions'][i,j]>=0]]=False
                changed[i,j,hidden]+=1000;changeda[i,j,~free]+=1000
        _,t2=v.evaluate(net,(changed,changeda,y,g),free,5,'lookahead','uniform',11,device,deadline)
        assert np.array_equal(t['actions'],t2['actions']) and np.allclose(t['prob'],t2['prob'],atol=1e-6)
        for stress in ['drop30','noise03']:
            _,t=v.evaluate(net,d,free,5,'entropy','uniform',11,device,deadline,stress)
            _,t2=v.evaluate(net,d,free,5,'entropy','uniform',11,device,deadline,stress)
            assert np.array_equal(t['actions'],t2['actions']) and np.allclose(t['prob'],t2['prob'],atol=1e-6)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        v.train(d,'memory',True,11,1,device,deadline,p)
        assert (p/'model.pt').is_file() and (p/'epochs.json').is_file()
    print('PASS: train, full reference, recurrent/local parity, prior-paid memory, all policies, cost, causal replay, hidden-value invariance, stress reproducibility')
if __name__=='__main__':main()
