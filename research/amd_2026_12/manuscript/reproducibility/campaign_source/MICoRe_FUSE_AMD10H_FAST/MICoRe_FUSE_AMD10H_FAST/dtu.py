"""Optional checksum-pinned two-mode DTU TEP subset. Stage on CPU, outside GPU billing."""
import argparse, hashlib, json, subprocess, shutil, pathlib
import numpy as np
from prepare import atomic, sha
from data import WINDOW, OFFSETS
P=pathlib.Path
FILES={1:(26003087,23924710848,'c79ecc6d12a5ccb49caffcd8f531feae'),2:(26003162,23897125720,'72ee75fdf6da8e59327f04fd4fd49662')}
README=(26775368,8493,'963359b135036c0b19951929798a8b46')
def md5(p):
    h=hashlib.md5()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(4*1024*1024),b''):h.update(v)
    return h.hexdigest()
def get(root,name,spec):
    p=root/name;fid,n,h=spec
    if p.exists() and p.stat().st_size==n and md5(p)==h:return p
    partial=p.with_suffix(p.suffix+'.part');need=n-(partial.stat().st_size if partial.exists() else 0)
    if shutil.disk_usage(root).free<need+1024**3:raise RuntimeError('insufficient disk for DTU file')
    subprocess.run(['curl','--fail','--location','--retry','4','--continue-at','-','--output',str(partial),f'https://ndownloader.figshare.com/files/{fid}'],check=True)
    if partial.stat().st_size!=n or md5(partial)!=h:raise RuntimeError(f'DTU checksum failed: {partial}')
    partial.replace(p);return p
def stage(root):
    root.mkdir(parents=True,exist_ok=True);get(root,'Readme.html',README)
    record={'source':'https://doi.org/10.11583/DTU.13385936.v1','files':{}}
    for mode,spec in FILES.items():
        p=get(root,f'TEP_Mode{mode}.h5',spec);record['files'][p.name]={'bytes':p.stat().st_size,'md5':spec[2],'sha256':sha(p)}
    record['readme_sha256']=sha(root/'Readme.html');atomic(root/'staged.json',record)
def extract(root, schema_review):
    """Require verified mapping and fixed onset; no inference from array shape alone.
    Operator checks source README and confirms time column, 41 measured channels in order,
    30h onset, 3min sampling. Only measured channels used; controller columns excluded.
    """
    import h5py
    root=P(root);r=json.loads((root/'staged.json').read_text());s=json.loads(P(schema_review).read_text())
    if s!={'readme_sha256':r['readme_sha256'],'time_column':0,'measured_columns':list(range(1,42)),'onset_hours':30,'sample_minutes':3,'reviewed':True}:raise ValueError('DTU mapping not reviewed; inspect official Readme.html')
    if sha(root/'Readme.html')!=r['readme_sha256']:raise ValueError('readme changed')
    for mode,spec in FILES.items():
        p=root/f'TEP_Mode{mode}.h5';e=r['files'][p.name]
        if p.stat().st_size!=spec[1] or e['md5']!=spec[2] or sha(p)!=e['sha256'] or md5(p)!=spec[2]:raise ValueError('DTU file changed')
    a=h5py.File(root/'TEP_Mode1.h5','r');b=h5py.File(root/'TEP_Mode2.h5','r')
    try:
        def grp(h,mode,f,mag):return h[f'Mode{mode}/SingleFault/SimulationCompleted/IDV{f}/Mode{mode}_IDVInfo_{f}_{mag}']
        # Match magnitudes across modes before examining any signals. Select largest available common magnitude.
        settings={}
        for f in range(1,21):
            for mag in (100,75,50,25):
                try:grp(a,1,f,mag);grp(b,2,f,mag);settings[f]=mag;break
                except KeyError:continue
            if f not in settings:raise ValueError(f'no common magnitude for fault {f}')
        def load(h,mode,ids,train):
            X=[];Y=[];I=[];missing=[]
            for f,mag in settings.items():
                g=grp(h,mode,f,mag)
                for n in ids:
                    key=f'Run{n}/processdata'
                    if key not in g:missing.append([f,n]);continue
                    ds=g[key]
                    if ds.ndim!=2 or ds.shape[0]<1200 or ds.shape[1]<42:raise ValueError('DTU unexpected schema')
                    times=np.asarray(ds[:,0],dtype=float);dt=np.diff(times)
                    # Source time unit can be hours, minutes, or seconds. Verify 3min spacing and onset index using units.
                    if not np.isfinite(times).all() or not (dt>0).all():raise ValueError('invalid time column')
                    step=float(np.median(dt));unit={.05:1,3.:60,180.:3600};u=next((v for k,v in unit.items() if np.isclose(step,k,rtol=.01,atol=1e-6)),None)
                    if u is None or not np.allclose(dt,step,rtol=.01,atol=1e-5):raise ValueError('unexpected DTU sample spacing')
                    onset=int(np.searchsorted(times,30*u,side='right'))
                    if onset not in (599,600,601):raise ValueError('DTU onset metadata mismatch')
                    if train:
                        for rel in [-40,-20,0,5,10,20,40,80,120,200,300,500]:
                            e=onset+rel;X.append(np.asarray(ds[e-WINDOW:e,1:42],dtype=np.float32));Y.append(0 if rel<=0 else f);I.append(n)
                    else:
                        X.append(np.asarray(ds[onset+OFFSETS[0]-WINDOW:onset+OFFSETS[-1],1:42],dtype=np.float32));Y.append(f);I.append(n)
            if missing:raise ValueError(f'DTU incomplete prespecified run grid: {missing[:20]} (total {len(missing)}). Revise protocol, do not silently omit runs.')
            return dict(x=np.asarray(X),y=np.asarray(Y),group=np.asarray(I),channels=[f'xmeas_{i}' for i in range(1,42)],free=22,classes=[str(i) for i in range(21)])
        # Global numeric run IDs disjoint across modes; cross-class dependence remains unverified.
        tr=load(a,1,range(1,51),True);te=load(b,2,range(51,101),False);return tr,te,settings
    finally:a.close();b.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=P,required=True);a=p.parse_args();stage(a.root)
