"""CPU staging. Verify pinned bytes; do not replace original manifests."""
import argparse, hashlib, json, pathlib, subprocess, sys, tempfile, urllib.request, zipfile, shutil
P=pathlib.Path
PIN='0baee71b52cf28458704e2e13d9ed91791861646'
DATASETS=['tep_rieth2017','chambers_lt_interventions_standard_v1','chambers_ground_truth','liuice_trainingdata_2027']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
def atomic(p,obj):
    p=P(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def verify(p,e):return p.is_file() and p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
def download(url,p,e):
    if verify(p,e): return
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.part')
    subprocess.run(['curl','--fail','--location','--retry','4','--retry-delay','3','--connect-timeout','30','--continue-at','-','--output',str(tmp),url],check=True)
    if not verify(tmp,e):raise RuntimeError(f'checksum mismatch: {tmp}; inspect/delete partial and retry')
    tmp.replace(p)
def stage(repo, name):
    mp=repo/'data/manifests'/f'{name}.json';m=json.loads(mp.read_text());raw=repo/'data/raw'/name
    if 'archive' in m:
        e=m['archive'];z=raw.parent/f'{name}.zip'
        if not all(verify(raw/x['path'],x) for x in m['files']):
            download(e['url'],z,e)
            with zipfile.ZipFile(z) as f:
                for x in m['files']:
                    p=raw/x['path'];p.parent.mkdir(parents=True,exist_ok=True)
                    if not p.resolve().is_relative_to(raw.resolve()):raise ValueError('unsafe path')
                    with f.open(x['path']) as a,open(p,'wb') as b:shutil.copyfileobj(a,b)
    else:
        for x in m['files']:
            e=next(e for e in m['downloads'] if e['sha256']==x['sha256']);download(e['url'],raw/x['path'],x)
    if not all(verify(raw/x['path'],x) for x in m['files']):raise ValueError(f'raw mismatch {name}')
    return sha(mp)
def check_prepared(repo,prepared):
    repo=P(repo).resolve();prep=json.loads(P(prepared).read_text())
    if prep.get('repo_commit')!=PIN or not prep.get('local_file_checks_pass'):raise ValueError('invalid preparation report')
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=PIN:raise ValueError('wrong repository commit')
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():raise ValueError('tracked repository changes')
    for n in DATASETS:
        mp=repo/'data/manifests'/f'{n}.json'
        if sha(mp)!=prep['manifests'][n]:raise ValueError(f'manifest mismatch {n}')
        m=json.loads(mp.read_text())
        if not all(verify(repo/'data/raw'/n/e['path'],e) for e in m['files']):raise ValueError(f'raw file mismatch {n}')
    expected={f'TEP_{kind}_{source}.{ext}' for kind in ('FaultFree','Faulty') for source in ('Training','Testing') for ext in ('f32','json')}
    if set(prep['converted'])!=expected:raise ValueError('converted file inventory mismatch')
    for name,h in prep['converted'].items():
        if sha(repo/'data/derived/tep_rieth2017'/name)!=h:raise ValueError(f'converted hash mismatch {name}')
    return prep

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=P,required=True);ap.add_argument('--out',type=P,required=True);a=ap.parse_args();repo=a.repo.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=PIN:raise SystemExit('Checkout exact pinned commit first')
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():raise SystemExit('Tracked repo modifications; use clean pinned checkout')
    # Reuse existing preparation only after re-verifying pinned raw and converted hashes.
    if (a.out/'prepared.json').is_file():
        try:check_prepared(repo,a.out/'prepared.json')
        except (OSError,ValueError,KeyError,TypeError) as exc:print('Existing preparation invalid; rebuilding:',exc,flush=True)
        else:print('Verified existing preparation; skipping download and conversion',flush=True);return
    if shutil.which('Rscript') is None:raise SystemExit('Rscript required before staging')
    hashes={}
    for n in DATASETS:
        print('STAGE',n,flush=True);hashes[n]=stage(repo,n)
    subprocess.run(['Rscript',str(repo/'experiments/convert_tep.R')],check=True,cwd=repo)
    sys.path.insert(0,str(repo/'src'));from micore_fuse.acquisition.tep_readiness import audit
    report=audit(repo);atomic(a.out/'tep_inventory.json',report)
    if not report['local_file_checks_pass']:raise SystemExit('TEP inventory failed')
    derived=repo/'data/derived/tep_rieth2017';atomic(a.out/'prepared.json',{'repo_commit':PIN,'manifests':hashes,'converted':{p.name:sha(p) for p in sorted(derived.glob('*')) if p.suffix in ('.json','.f32')},'converter_sha256':sha(repo/'experiments/convert_tep.R'),'local_file_checks_pass':True,'status':'exploratory_only_seed_independence_and_protocol_not_certified'})
if __name__=='__main__':main()
