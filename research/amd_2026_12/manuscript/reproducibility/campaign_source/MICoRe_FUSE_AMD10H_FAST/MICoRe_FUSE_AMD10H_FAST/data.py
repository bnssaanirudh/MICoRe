"""Benchmark adapters. Independent run grouping; no signal metadata in inputs."""
import json, pathlib, numpy as np, pandas as pd
P=pathlib.Path
S=[f'xmeas_{i}' for i in range(1,23)]+[f'xmv_{i}' for i in range(1,12)]
G=[f'xmeas_{i}' for i in range(23,42)]
TRAIN=list(range(201,326)); DEV=list(range(326,351)); CAL=list(range(351,451)); TEST=list(range(451,501))
# Use only training file for fitting. Fresh testing-file IDs for exploratory development. Reserve cal/test unopened.
WINDOW=20; OFFSETS=[-5,0,5,10,20,40,80]
def key_index(a,cols,nc,lo,N,run_count=500,chunk=500_000):
    n=a.shape[1]
    if n!=nc*run_count*N:raise ValueError('unexpected TEP key grid size')
    idx=np.full(n,-1,dtype=np.int32 if n<2**31 else np.int64)
    axes=[cols.index(c) for c in ('faultNumber','simulationRun','sample')]
    for start in range(0,n,chunk):
        end=min(n,start+chunk);blocks=[a[c,start:end] for c in axes]
        for block,low,high in zip(blocks,(lo,1,1),(lo+nc-1,run_count,N)):
            if not (np.isfinite(block).all() and (block>=low).all() and (block<=high).all() and (block==np.floor(block)).all()):raise ValueError('invalid TEP metadata key')
        f,r,t=(v.astype(np.int64) for v in blocks);keys=((f-lo)*run_count+r-1)*N+t-1
        if np.any(idx[keys]!=-1):raise ValueError('duplicate TEP metadata key')
        # A duplicate inside this chunk also leaves a missing slot in the final grid.
        idx[keys]=np.arange(start,end,dtype=idx.dtype)
    if (idx<0).any():raise ValueError('incomplete or duplicate TEP metadata grid')
    return idx.reshape(nc,run_count,N)

def read_tep(repo, source, ids, *, train=False):
    if set(ids)&set(range(1,201)):raise ValueError('historical run IDs forbidden')
    if train and (source!='training' or set(ids)-set(TRAIN)):raise ValueError('not a training allocation')
    if not train and (source!='testing' or set(ids)-set(DEV)):raise ValueError('only exploratory development is enabled')
    root=repo/'data/derived/tep_rieth2017';xs=[];ys=[];groups=[];faults=[];ends=[]
    for kind in ['FaultFree','Faulty']:
        stem=f'TEP_{kind}_{source.title()}';m=json.loads((root/(stem+'.json')).read_text());cols=m['columns'];n=m['nrow'];N=500 if source=='training' else 960
        a=np.memmap(root/(stem+'.f32'),dtype='<f4',mode='r',shape=(len(cols),n))
        lo=0 if kind=='FaultFree' else 1;nc=1 if lo==0 else 20
        idx=key_index(a,cols,nc,lo,N);channels=[cols.index(c) for c in S+G]
        for j in range(nc):
            label=j+lo
            for i in ids:
                rows=idx[j,i-1];
                if train:
                    # Rieth onset at sample 20; include causal transition windows.
                    for end in [20,25,30,40,45,50,60,80,100,140,180,240,320,400,480]:
                        xs.append(a[np.ix_(channels,rows[end-WINDOW:end])].T.copy());ys.append(0 if end<=20 else label);groups.append(i);faults.append(label);ends.append(end)
                else:
                    # continuous segment from 20 samples before first checkpoint through +80
                    start=160+OFFSETS[0]-WINDOW;stop=160+OFFSETS[-1]
                    xs.append(a[np.ix_(channels,rows[start:stop])].T.copy());ys.append(label);groups.append(i);faults.append(label);ends.append(160)
    return dict(x=np.asarray(xs,dtype=np.float32),y=np.asarray(ys),group=np.asarray(groups),fault=np.asarray(faults),end=np.asarray(ends),channels=S+G,free=len(S),classes=[str(i) for i in range(21)])

def physical(repo,dataset):
    split=json.loads((repo/'results/protocol/splits.json').read_text());train=[];test=[]
    if dataset=='chambers':
        channels=['ir_1','ir_2','ir_3','vis_1','vis_2','vis_3','angle_1','angle_2','current'];free=6
        root=repo/'data/raw/chambers_lt_interventions_standard_v1/lt_interventions_standard_v1';names=split['chambers'];classes=sorted({n.rsplit('_',1)[0] for n in names['development']});assert set(classes)=={n.rsplit('_',1)[0] for n in names['test']}
        for role,target in [('development',train),('test',test)]:
            for n in names[role]:
                d=pd.read_csv(root/f'uniform_{n}.csv',usecols=['timestamp']+channels).sort_values('timestamp');x=d[channels].to_numpy(np.float32);y=classes.index(n.rsplit('_',1)[0]);target.append((n,x,y,None))
        sig=json.loads((repo/'results/structure/chambers_signatures.json').read_text())['signatures'];signature=np.array([[c in sig[k]['SG'] for c in channels] for k in classes],np.float32)
    else:
        channels=['Intercooler_pressure','intake_manifold_pressure','air_mass_flow','engine_speed','throttle_position','wastegate_position','injected_fuel_mass','intercooler_temperature'];free=7;root=repo/'data/raw/liuice_trainingdata_2027';rec=split['liuice']['recordings'];classes=sorted({v['class'] for v in rec.values()});signature=None
        onsets={n:float(t) for n,t in (l.split() for l in next(root.rglob('ftp75city2_fault_time.txt')).read_text().splitlines()[1:] if l.strip())}
        # WLTP -> FTP only for common classes; iml is not evaluated on absent FTP class.
        classes=sorted({v['class'] for n,v in rec.items() if n.startswith('ftp75')})
        for n,v in rec.items():
            if v['class'] not in classes:continue
            x=pd.read_csv(next(root.rglob(n+'.csv')),usecols=channels)[channels].to_numpy(np.float32);y=classes.index(v['class']);onset=None if v['class']=='nominal' else (120. if n.startswith('wltp') else onsets[n]);(train if n.startswith('wltp') else test).append((n,x,y,onset))
    def windows(recs):
        X=[];Y=[];I=[]
        for n,x,y,onset in recs:
            if dataset=='liuice':
                # 5s causal history at 20Hz; downsample to 20 points, stride 1s.
                for end in range(100,len(x)+1,20):
                    e=(end-1)/20;s=(end-100)/20
                    if onset is None:lab=y
                    elif e<=onset:lab=classes.index('nominal')
                    elif s>=onset+15:lab=y
                    else:continue
                    X.append(x[end-100:end:5]);Y.append(lab);I.append(n)
            else:
                for end in range(20,len(x)+1,20):X.append(x[end-20:end]);Y.append(y);I.append(n)
        return dict(x=np.array(X,dtype=np.float32),y=np.array(Y),group=np.array(I),channels=channels,free=free,classes=classes,signature=signature)
    return windows(train),windows(test)
