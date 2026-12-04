from pathlib import Path
import nbformat,base64,io,zipfile
ROOT=Path(__file__).resolve().parent
iozip=io.BytesIO()
with zipfile.ZipFile(iozip,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for f in [ROOT/'run_next.py',ROOT/'core'/'micore_fuse_v3.py',ROOT/'README.md',ROOT/'docs'/'EXPERIMENT_DESIGN.md']:
  z.write(f,arcname=f.relative_to(ROOT).as_posix())
b64=base64.b64encode(iozip.getvalue()).decode()
nb=nbformat.v4.new_notebook(metadata={'colab':{'provenance':[]},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
nb.cells=[nbformat.v4.new_markdown_cell('''# MICoRe-FUSE V4 — one-click synthetic development runner

Runs **N22, N23, N30, N24, N25, N26** in that priority order. `PAPER` mode is selected by default, with NEW development seeds disjoint from the original N11 frozen study. All results are exploratory; they are not the final held-out confirmation. CPU only, may take several minutes. N27 (optional DoWhy external baseline) and N28 (requires real physical data) are excluded from this batch.'''),
nbformat.v4.new_code_cell('''import sys,subprocess,importlib.util
need=[name for mod,name in [('numpy','numpy'),('pandas','pandas'),('scipy','scipy'),('sklearn','scikit-learn'),('matplotlib','matplotlib')] if importlib.util.find_spec(mod) is None]
if need:subprocess.check_call([sys.executable,'-m','pip','install','-q',*need])
print('Environment ready')'''),
nbformat.v4.new_code_cell('''import base64,io,zipfile,pathlib
WORK_ROOT=pathlib.Path('/content/MICoRe_FUSE_V4_DEVELOPMENT') if pathlib.Path('/content').exists() else pathlib.Path.cwd()/'MICoRe_FUSE_V4_DEVELOPMENT'
WORK_ROOT.mkdir(parents=True,exist_ok=True)
PAYLOAD_B64 = '''+repr(b64)+'''
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD_B64))) as z:z.extractall(WORK_ROOT)
print('Source embedded and ready:',WORK_ROOT)'''),
nbformat.v4.new_code_cell('''RUN_MODE='PAPER' # run 'SMOKE' only for quick checks
RUN_EXPERIMENTS=['N22','N23','N30','N24','N25','N26']
AUTO_DOWNLOAD=True
import sys,subprocess,shutil,hashlib,json
ROOT_OUTPUT=WORK_ROOT/'results'
for eid in RUN_EXPERIMENTS:
    print('\\n---',eid,'---',flush=True)
    subprocess.run([sys.executable,str(WORK_ROOT/'run_next.py'),'--experiment',eid,'--mode',RUN_MODE,'--out',str(ROOT_OUTPUT)],check=True)
    result=json.loads((ROOT_OUTPUT/eid/'manifest.json').read_text())
    print(eid,'status:',result['results']['status'],flush=True)
archive=shutil.make_archive(str(WORK_ROOT/f'MICoRe_FUSE_V4_SIX_DEVELOPMENT_STUDIES_{RUN_MODE}'),'zip',root_dir=ROOT_OUTPUT)
print('Download archive',archive)
if AUTO_DOWNLOAD:
    try:
        from google.colab import files
        files.download(archive)
    except ImportError:
        print('Local environment, ZIP saved:',archive)''')]
p=ROOT/'notebooks'/'N22_N23_N30_N24_N25_N26_MASTER_PAPER_RUNNER.ipynb'
nbformat.validate(nb);nbformat.write(nb,p)
print('Master notebook:',p,p.stat().st_size)
