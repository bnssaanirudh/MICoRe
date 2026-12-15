"""Synthetic fixtures for software checks ONLY; no experimental evidence."""
import time,numpy as np,torch,pytest
from campaign import Model,episode,revision,metrics,fit,devcheck,scale_fit,pick,Deadline
from data import TRAIN,DEV,CAL,TEST,OFFSETS,WINDOW,read_tep

torch.set_num_threads(1)
def test_split():
    allids=TRAIN+DEV+CAL+TEST
    assert len(allids)==len(set(allids))==300 and min(allids)==201
    with pytest.raises(ValueError):read_tep(None,'testing',TEST)
    with pytest.raises(ValueError):read_tep(None,'training',[1],train=True)
@pytest.mark.parametrize('kind',['gru','mlp','tcn'])
def test_hidden_values(kind):
    torch.manual_seed(3);m=Model(4,3,kind).eval();x=torch.rand(2,20,4);mask=torch.zeros_like(x,dtype=torch.bool);mask[:,:,:2]=True
    y=x.clone();y[:,:,2:]=999999
    for a,b in zip(m(x,mask),m(y,mask)):assert torch.equal(a,b)
@pytest.mark.parametrize('policy',['fixed','random','entropy','decision','structural','physics','shuffled_physics'])
def test_budget_and_future(policy):
    torch.manual_seed(1);model=Model(4,3).eval();L=WINDOW+OFFSETS[-1]-OFFSETS[0];x=np.random.default_rng(12).normal(size=(2,L,4)).astype('f4');y=x.copy();y[:,20:,:]+=1000;sig=np.array([[1,1,1,0],[0,1,0,1],[0,0,1,1]],dtype='f4');deadline=time.monotonic()+30
    a,b,c,e=episode(model,x,2,7,policy,np.random.default_rng(1),deadline,torch.device('cpu'),OFFSETS,sig)
    q,r,s,_=episode(model,y,2,7,policy,np.random.default_rng(1),deadline,torch.device('cpu'),OFFSETS,sig)
    assert np.array_equal(a[:,0],q[:,0]);assert np.array_equal(c,s);assert (c[:,-1]==7).all();assert (np.diff(c,axis=1)>=0).all()
def test_revision():
    p=np.array([[[.8,.2],[.1,.9],[.9,.1]],[[.8,.2],[.1,.9],[.9,.1]]]);y=np.array([[0,0,0],[0,1,1]])
    z,hr,br,miss=revision(p,y,.7);assert hr.sum()==2 and br.sum()==2;z,hr,br,miss=revision(p,y,2);assert hr.sum()==0 and br.sum()==0

def test_missing_zero_and_scaler():
    x=np.ones((3,20,4),np.float32);x[0,:,0]=np.nan;mu,sd=scale_fit(x);assert np.isfinite(mu).all() and (sd==1).all()
    m=Model(4,3);a=torch.zeros((1,20,4));a[:,:,1]=float('nan');v=torch.isfinite(a);assert torch.isfinite(m(a,v)[0]).all()
def test_train_checkpoint(tmp_path):
    x=np.random.default_rng(1).normal(size=(24,20,4)).astype('f4');y=np.arange(24)%3
    m=fit(x,y,3,2,'gru',torch.device('cpu'),time.monotonic()+30,1,11,tmp_path);assert (tmp_path/'model.pt').is_file();assert (tmp_path/'epochs.json').is_file()
def test_amd_gate():
    if not torch.version.hip or not torch.cuda.is_available():
        with pytest.raises(RuntimeError):devcheck()
def test_deadline():
    m=Model(4,3);x=np.zeros((2,20,4),np.float32)
    with pytest.raises(Deadline):episode(m,x,2,2,'fixed',np.random.default_rng(1),time.monotonic()-1,torch.device('cpu'))

def test_graph_hidden_mask():
    m=Model(4,3,'graph',adj=np.ones((4,4),dtype='f4')).eval();x=torch.rand(3,20,4);mask=torch.zeros_like(x,dtype=torch.bool);mask[:,:,:2]=True;y=x.clone();y[:,:,2:]=float('nan')
    assert torch.equal(m(x,mask)[0],m(y,mask)[0])

def test_descriptive_bootstrap(tmp_path):
    from summarize import contrast
    y=np.array([[0],[1]]);g=np.array([201,202]);p=np.array([[[.9,.1]],[[.1,.9]]]);b=1-p
    np.savez(tmp_path/'a.npz',prob=p,y=y,group=g,cost=np.ones_like(y));np.savez(tmp_path/'b.npz',prob=b,y=y,group=g,cost=np.ones_like(y));r=contrast(tmp_path/'a.npz',tmp_path/'b.npz');assert r['n_groups']==2 and r['mean_group_accuracy_delta']==[1.0]
    np.savez(tmp_path/'b.npz',prob=b,y=y,group=g,cost=np.zeros_like(y))
    with pytest.raises(ValueError):contrast(tmp_path/'a.npz',tmp_path/'b.npz')

@pytest.mark.parametrize('stress',['drop30','noise03','bias','outage','drift','stale3','stuck'])
def test_stress_accounting(stress):
    model=Model(4,3);x=np.random.default_rng(1).normal(size=(3,20,4)).astype('f4');p,b,c,e=episode(model,x,2,2,'decision',np.random.default_rng(7),time.monotonic()+15,torch.device('cpu'),stress=stress)
    assert np.isfinite(p).all() and (c==2).all()

def test_metric_early_isolation():
    y=np.array([[0,0,1,1,1,1,1],[0,0,0,0,0,0,0]]);p=np.eye(2)[y].astype(float);c=np.zeros_like(y);r=metrics(p,p,c,y,np.array([1,2]),['0','1']);assert r['early_isolation']['detected']==1 and r['early_isolation']['mean_minutes_among_detected']==15 and r['early_isolation']['pre_fault_false_alarm_rate']==0 and r['macro_f1_by_step']==[1.]*7

@pytest.mark.parametrize('kind',['gru','graph'])
def test_cached_recurrence_and_quadrature_parity(kind):
    from campaign import recurrent_prefix,current_prediction,hypothetical_probabilities
    torch.manual_seed(22)
    model=Model(9,5,kind,adj=np.ones((9,9),dtype='f4') if kind=='graph' else None).eval()
    x=torch.randn(8,20,9);mask=torch.rand_like(x)>.4
    prefix=recurrent_prefix(model,x,mask)
    for a,b in zip(model(x,mask),current_prediction(model,x,mask,prefix)):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    for policy in ('entropy','decision'):
        a=pick(model,x,mask,[6,7,8],policy,np.random.default_rng(1))
        b=pick(model,x,mask,[6,7,8],policy,np.random.default_rng(1),prefix=prefix)
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    x2=x.clone();x2[:,-1,6]=100.
    torch.testing.assert_close(recurrent_prefix(model,x2,mask),prefix)

@pytest.mark.parametrize('kind',['mlp','tcn'])
def test_nonrecurrent_chunk_parity(kind,monkeypatch):
    torch.manual_seed(3);m=Model(6,4,kind).eval();x=torch.rand(3,20,6);mask=torch.rand_like(x)>.5
    monkeypatch.setenv('MICORE_HYP_BATCH','1');a=pick(m,x,mask,[3,4,5],'entropy',np.random.default_rng(1))
    monkeypatch.setenv('MICORE_HYP_BATCH','512');b=pick(m,x,mask,[3,4,5],'entropy',np.random.default_rng(1))
    torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)

def test_fast_grid_matches_sorted_keys():
    from data import key_index
    g=np.array([(f,r,t) for f in range(1,4) for r in range(1,5) for t in range(1,6)],dtype='f4').T
    p=np.random.default_rng(3).permutation(g.shape[1]);a=g[:,p];cols=['faultNumber','simulationRun','sample']
    ix=key_index(a,cols,3,1,5,run_count=4,chunk=7)
    assert np.array_equal(a[:,ix.ravel()],g)
    a[:,0]=a[:,1]
    with pytest.raises(ValueError):key_index(a,cols,3,1,5,run_count=4,chunk=7)
