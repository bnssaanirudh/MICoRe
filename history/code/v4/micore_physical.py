from micore_common import *
import zipfile, re, io, shutil, requests
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

CHAMBER_URL='https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_crl_benchmark_v1.zip'
PRONTO_URL='https://zenodo.org/records/1341583/files/PRONTO%20benchmark%20case%20study.zip?download=1'
DATASETS={'chamber':(CHAMBER_URL,'8ec492afffd0142abd70b1fa7082b104'),'pronto':(PRONTO_URL,'13b7464b88bd0a011c20cb26712e48e5')}
CLASSES=['obs','red','green','blue','pol_1','pol_2']
ALLOW=['current','ir_1','vis_1','ir_2','vis_2','ir_3','vis_3','diode_ir_1','diode_vis_1','diode_ir_2','diode_vis_2','diode_ir_3','diode_vis_3']

def md5(path):
    h=hashlib.md5()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
def download(dataset, root):
    url,expected=DATASETS[dataset]; root=Path(root); root.mkdir(parents=True,exist_ok=True); final=root/(dataset+'.zip'); partial=root/(dataset+'.zip.part'); receipt=root/(dataset+'_download.json')
    if final.exists() and receipt.exists():
        r=json.loads(receipt.read_text());
        if r.get('md5')==expected and r.get('size')==final.stat().st_size: return
    if final.exists() and md5(final)==expected:
        atomic_json(receipt,{'url':url,'md5':expected,'size':final.stat().st_size}); return
    if final.exists(): raise RuntimeError('Invalid final archive; move it aside before retry')
    # Resume range transfers; no fake data if server denies or session interrupted.
    cmd=['curl','--location','--fail','--connect-timeout','30','--max-time','2400','--retry','1','--retry-max-time','2400','--continue-at','-','--output',str(partial),url]
    subprocess.run(cmd,check=True,timeout=2600)
    actual=md5(partial)
    if actual!=expected: raise RuntimeError(f'Checksum mismatch {actual}; partial retained for audit, inspect before retry')
    with zipfile.ZipFile(partial) as z: assert len(z.infolist())>0
    os.replace(partial,final); atomic_json(receipt,{'url':url,'md5':actual,'size':final.stat().st_size})

def inventory(dataset,root):
    root=Path(root); zpath=root/(dataset+'.zip'); rows=[]
    with zipfile.ZipFile(zpath) as z:
        for f in z.infolist(): rows.append({'member':f.filename,'bytes':f.file_size,'compressed_bytes':f.compress_size})
    p=root/(dataset+'_inventory.csv'); tmp=p.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); os.replace(tmp,p)

def local_zip(root,dataset):
    # Sequential copy to ephemeral local SSD avoids many remote Drive seeks.
    source=Path(root)/(dataset+'.zip'); dest=Path('/tmp')/('micore_'+dataset+'.zip'); stamp=dest.with_suffix('.json'); rec=json.loads((Path(root)/(dataset+'_download.json')).read_text())
    if dest.exists() and stamp.exists() and json.loads(stamp.read_text())==rec and dest.stat().st_size==rec['size']: return dest
    tmp=dest.with_suffix('.part'); shutil.copyfile(source,tmp)
    if md5(tmp)!=rec['md5']: raise RuntimeError('Local archive copy hash mismatch')
    os.replace(tmp,dest); atomic_json(stamp,rec); return dest

def image_features(raw):
    with Image.open(io.BytesIO(raw)) as im:
        a=np.asarray(im.convert('RGB').resize((16,16)),dtype=float)/255.
    f=[a.mean((0,1)),a.std((0,1))]
    for x in range(0,16,4):
        for y in range(0,16,4): f.append(a[x:x+4,y:y+4].mean((0,1)))
    return np.concatenate(f)

def chamber_features(root,cls,n=1200):
    root=Path(root); out=root/'chamber_features'/cls; out.mkdir(parents=True,exist_ok=True); p=out/'paired.npz'; receipt=out/'receipt.json'
    if p.exists() and receipt.exists() and json.loads(receipt.read_text()).get('sha256')==sha(p): return
    exp='buchholz_1_'+cls; zpath=local_zip(root,'chamber')
    with zipfile.ZipFile(zpath) as z:
        names=z.namelist(); candidates=[x for x in names if x.lower().endswith('.csv') and (Path(x).stem==exp or exp in Path(x).parts)]
        good=[]
        for name in candidates:
            with z.open(name) as f: head=pd.read_csv(f,nrows=0)
            if 'image_file' in head and 'timestamp' in head: good.append(name)
        if len(good)!=1: raise RuntimeError(f'{exp}: expected unique observation CSV, found {good}; inspect inventory')
        with z.open(good[0]) as f: df=pd.read_csv(f)
        df=df.sort_values('timestamp',kind='stable').reset_index(drop=True); cols=[x for x in ALLOW if x in df and pd.to_numeric(df[x],errors='coerce').notna().mean()>.95]
        if not cols: raise RuntimeError('No documented indirect sensor columns')
        valid=np.flatnonzero(df.image_file.notna().to_numpy()); valid=valid[np.linspace(0,len(valid)-1,min(n,len(valid)),dtype=int)] if len(valid) else valid
        if len(valid)<200: raise RuntimeError('Insufficient paired images')
        # Match exact documented image_file key inside the same named experiment, not by row ordering.
        bybase={}; scoped=[x for x in names if exp in x and '_synth_det' not in x];
        for x in scoped:
            if Path(x).suffix.lower() in ('.png','.jpg','.jpeg','.bmp'): bybase.setdefault(Path(x).name,[]).append(x)
        numeric=[]; visual=[]; keys=[]; times=[]
        for i in valid:
            key=str(df.loc[i,'image_file']); options=bybase.get(Path(key).name,[])
            if len(options)>1:
                size64=[x for x in options if '64' in Path(x).parts or '64' in Path(x).stem]; options=size64
            if len(options)!=1: raise RuntimeError(f'Image key {key}: {len(options)} unique matches; no positional fallback')
            visual.append(image_features(z.read(options[0]))); numeric.append(pd.to_numeric(df.loc[i,cols],errors='coerce').to_numpy(float)); keys.append(key); times.append(float(df.loc[i,'timestamp']))
        if len(set(keys))!=len(keys): raise RuntimeError('Duplicate image pairing keys')
    atomic_npz(p,numeric=np.array(numeric),visual=np.array(visual),key=np.array(keys),timestamp=np.array(times),columns=np.array(cols))
    atomic_json(receipt,{'experiment':exp,'n':len(keys),'columns':cols,'sha256':sha(p),'source_archive_md5':DATASETS['chamber'][1],'endpoint':'assigned regime; not compliance truth'})

def physical_benchmark(root, dataset, X1,X2,y,train,test,groups):
    # Physically grounded diagnostic with weak regime templates, NOT a validated graph-specific V4 test.
    root=Path(root); out=root/(dataset+'_pilot'); out.mkdir(exist_ok=True); y=np.asarray(y,int); train=np.asarray(train,int);test=np.asarray(test,int)
    if len(set(train)&set(test)): raise ValueError('Split leakage')
    if not np.array_equal(np.unique(y[train]),np.unique(y[test])) or 0 not in y[train]: raise ValueError('Every class incl. control must be present on both sides')
    def prep(X):
        imp=SimpleImputer(strategy='median').fit(X[train]); X=imp.transform(X); sc=StandardScaler().fit(X[train]); return sc.transform(X)
    a,b=prep(X1),prep(X2); Y=np.c_[a,b]; d=len(np.unique(y))-1; classes=np.unique(y); assert np.array_equal(classes,np.arange(d+1))
    ctl=train[y[train]==0]; mean=Y[ctl].mean(0); C=LedoitWolf().fit(Y[ctl]).covariance_+1e-5*np.eye(Y.shape[1]); A=np.column_stack([Y[train[y[train]==c]].mean(0)-mean for c in classes[1:]])
    # Paired observation-space dictionary, fitted only from training regime labels.
    z=Y[test]-mean; mask=np.ones_like(z,bool); scores={}
    for name,cov in [('V4_template_full',C),('V4_template_diagonal',np.diag(np.diag(C)))]:
        scores[name]=abs(sparse_scores(z,mask,A,cov,lam=1.1))
    for name,xx in [('sensor_only',a),('image_or_second_only',b),('early_fusion',Y)]:
        for model,clf in [('LR',LogisticRegression(max_iter=300,class_weight='balanced')),('HGB',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=41))]:
            clf.fit(xx[train],y[train]); scores[name+'_'+model]=clf.predict_proba(xx[test])[:,1:]
    scores['late_fusion_LR']=(scores['sensor_only_LR']+scores['image_or_second_only_LR'])/2
    truth=(y[test,None]==classes[None,1:]); rows=[]
    for name,s in scores.items():
        # no query labels for thresholds; assigned target ranking is evaluated only on non-control rows
        act=y[test]>0; rows.append({'method':name,'target_ap':float(average_precision_score(truth.ravel(),s.ravel())), 'top1_on_intervention':float((s[act].argmax(1)+1==y[test][act]).mean()),'n_test':len(test)})
    atomic_npz(out/'predictions.npz',truth=truth,labels=y[test],groups=np.asarray(groups,dtype=str)[test],train_idx=train,test_idx=test,**scores); atomic_json(out/'result.json',{'endpoint':'assigned condition/fault target ranking, not individual compliance or graph inference','rows':rows,'predictions_sha256':sha(out/'predictions.npz')})

def chamber_pilot(root):
    root=Path(root); packs=[np.load(root/'chamber_features'/c/'paired.npz',allow_pickle=False) for c in CLASSES]; cols=[x for x in packs[0]['columns'] if all(x in p['columns'] for p in packs)]
    if not cols: raise RuntimeError('No common allowed sensor columns')
    X1=[]; X2=[]; y=[]; tr=[];te=[]; groups=[]; offset=0
    for c,p in enumerate(packs):
        n=len(p['timestamp']); X1.append(p['numeric'][:,[list(p['columns']).index(x) for x in cols]]); X2.append(p['visual']); y.extend([c]*n); groups.extend([CLASSES[c]]*n); tr.extend(offset+np.arange(int(.6*n))); te.extend(offset+np.arange(int(.8*n),n));offset+=n
    physical_benchmark(root,'chamber',np.vstack(X1),np.vstack(X2),y,tr,te,groups)
    atomic_json(root/'chamber_pilot'/'split_audit.json',{'independent_run_validation':False,'reason':'one documented experiment per regime; first 60% train, final 20% test, middle 20% gap; within-experiment temporal pilot only','allowlist':cols,'classes':CLASSES})

def pronto_manifest(root):
    # This explicit verified adapter requires actual run/episode labels and synchronization evidence.
    # It never guesses classes from filenames and never treats a random row as an independent run.
    root=Path(root); manifest=root/'pronto_verified_manifest.csv'; template=root/'pronto_manifest_TEMPLATE.csv'
    cols=['run_id','condition','view1_csv','view2_csv','pair_key','label_source','alignment_source','view1_columns','view2_columns']
    if not manifest.exists():
        pd.DataFrame(columns=cols).to_csv(template,index=False)
        atomic_json(root/'pronto_gate.json',{'status':'BLOCKED','reason':'Verified episode label and synchronized paired-view manifest not supplied. Inventory is available; complete template using official technical report/operation log. No scores generated.'});return
    m=pd.read_csv(manifest,dtype=str).fillna(''); assert all(c in m for c in cols) and len(m)>0 and not m.run_id.duplicated().any()
    if (m[cols]=='').any().any(): raise ValueError('Manifest has incomplete evidence fields')
    conditions=['control']+sorted(set(m.condition)-{'control'}); assert 'control' in set(m.condition)
    from sklearn.model_selection import GroupShuffleSplit
    X1=[];X2=[];y=[];groups=[]; feature_sets=None
    for row in m.itertuples():
        paths=[(root/row.view1_csv).resolve(),(root/row.view2_csv).resolve()]; assert all(p.is_relative_to(root.resolve()) for p in paths)
        a,b=[pd.read_csv(p) for p in paths]; key=row.pair_key; ca=row.view1_columns.split('|'); cb=row.view2_columns.split('|'); assert key not in ca+cb and not a[key].duplicated().any() and not b[key].duplicated().any()
        if feature_sets is None: feature_sets=(ca,cb)
        assert feature_sets==(ca,cb)
        a=a[[key]+ca].rename(columns={x:'a_'+x for x in ca}); b=b[[key]+cb].rename(columns={x:'b_'+x for x in cb}); joined=a.merge(b,on=key,how='inner',validate='one_to_one'); assert len(joined)>=20
        X1.append(joined[['a_'+x for x in ca]].apply(pd.to_numeric,errors='raise').to_numpy()); X2.append(joined[['b_'+x for x in cb]].apply(pd.to_numeric,errors='raise').to_numpy()); y.extend([conditions.index(row.condition)]*len(joined));groups.extend([row.run_id]*len(joined))
    y=np.array(y); groups=np.array(groups); tr=[];te=[]
    for c in np.unique(y):
        ids=np.unique(groups[y==c]); assert len(ids)>=2, 'At least two independent verified runs per condition required'; ids=np.random.default_rng(721+c).permutation(ids); cut=max(1,int(.65*len(ids))); tr.extend(np.flatnonzero(np.isin(groups,ids[:cut])));te.extend(np.flatnonzero(np.isin(groups,ids[cut:])))
    assert not set(groups[tr])&set(groups[te]); physical_benchmark(root,'pronto',np.vstack(X1),np.vstack(X2),y,tr,te,groups); atomic_json(root/'pronto_gate.json',{'status':'EXECUTED_MANIFEST_PROTOCOL','manifest_sha256':sha(manifest),'conditions':conditions,'user_verified_manifest_required':True})

if __name__=='__main__':
    op,root,*args=sys.argv[1:]; root=Path(root)
    if op=='download': download(args[0],root)
    elif op=='inventory': inventory(args[0],root)
    elif op=='features': chamber_features(root,args[0])
    elif op=='pilot': chamber_pilot(root)
    elif op=='pronto': pronto_manifest(root)
