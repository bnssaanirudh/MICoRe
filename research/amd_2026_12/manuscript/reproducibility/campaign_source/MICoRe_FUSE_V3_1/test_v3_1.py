import time, tempfile
from pathlib import Path
import numpy as np
import torch
import v3_1 as q

def main():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    dev=torch.device('cpu'); deadline=time.monotonic()+180
    for budget in [0,1,3,5,10,19]:
        for when in ['early','uniform']:
            quotas=[q.schedule_quota(t,49,budget,when) for t in range(49)]
            assert sum(quotas)==budget
            if budget and when=='early': assert quotas[1]>0 and not any(quotas[9:])
    x=np.random.default_rng(8).normal(size=(3,260,52)).astype('float32')
    y=np.repeat(np.array([0,1,9])[:,None],49,axis=1);y[:,0]=0
    ds={'y':y[:,-1],'group':np.arange(3),'classes':[str(k) for k in range(21)]}
    model=q.Net('tcn',width=16).eval()
    def replay(pol,b=5,arr=x,stress='clean',seed=5):
        return q.replay_batch(model,arr,y,33,b,pol,'early',np.random.default_rng(seed),deadline,dev,False,stress,np.random.default_rng(14))
    a=replay('fixed'); assert np.all(np.concatenate(a[3],1)==np.arange(33,38))
    assert np.all(np.concatenate(replay('fixed_repeat')[3],1)==33)
    for pol in ['fixed','random','entropy','decision','oracle']:
        b=replay(pol,1);assert np.isfinite(b[0]).all() and (b[2][:,-1]==1).all()
    xp=x.copy();xp[:,60:]+=100
    assert np.array_equal(a[0][:,:9],replay('fixed',arr=xp)[0][:,:9])
    assert np.array_equal(replay('fixed',0,stress='drop30',seed=0)[0],replay('random',0,stress='drop30',seed=1)[0])
    ob=q.observability(model,x,ds,33,dev,deadline)
    assert ob['optional_one_query_hindsight']>=ob['zero']
    for kind in ['gru','tcn','transformer']:
        m=q.Net(kind,width=16); xt=torch.from_numpy(x[:,:20]);p=q.probs(m(xt,q.mask(xt,16)),True)
        assert p.shape==(3,21) and torch.allclose(p.sum(1),torch.ones(3),atol=1e-6)
    with tempfile.TemporaryDirectory() as t:
        p=Path(t); m=q.train(x[:,:20],y[:,-1],33,'tcn',11,dev,deadline,1,p)
        assert (p/'model.pt').exists()
        report,trace=q.evaluate(m,ds,x,33,1,'fixed','early',11,deadline,dev,True)
        assert trace['actions'].shape==(3,49,1) and report['final_cost']==1
    print('PASS: schedule, rotation/repeat, policies, costs, causal replay, matched corruption, oracle, backbones, training/evaluation')
if __name__=='__main__':main()
