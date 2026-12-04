from pathlib import Path
import io,zipfile,base64,nbformat
ROOT=Path(__file__).resolve().parent
zip_io=io.BytesIO()
with zipfile.ZipFile(zip_io,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in [ROOT/'run_next.py',ROOT/'core'/'micore_fuse_v3.py',ROOT/'README.md',ROOT/'docs'/'EXPERIMENT_DESIGN.md',ROOT/'docs'/'REAL_DATA_CONTRACT.md']:
        z.write(p,arcname=p.relative_to(ROOT).as_posix())
payload=base64.b64encode(zip_io.getvalue()).decode()
EXPS={
'N22_Upstream_Downstream_Residual_Leakage':'Does noisy parent measurement cause spurious downstream localization? Ridge vs nonparametric residuals; true versus edge-deleted graph.',
'N23_Fair_Fusion_vs_Strong_Baselines':'Most important: do matched strong baselines and an ablated likelihood feature explain away the fusion advantage?',
'N24_Hungarian_Anchor_Alignment_Stress':'Evaluate hidden anchor-to-mechanism matching with graph errors and missing anchor environments.',
'N25_Correlation_Missing_View_Fusion':'Locate conditions where dependence-aware likelihood fusion actually helps, especially when both views are available.',
'N26_Conformal_GlobalNull_Drift':'Measure stationary versus shifted global-control FPR, Bonferroni versus max-score conformal calibration.',
'N27_DoWhy_GCM_External_Causal_Baseline':'Direct official DoWhy GCM conditional anomaly-scoring baseline. Requires dowhy package.',
'N28_Authentic_Physical_Data_Strict_Gate':'Fail closed without authentic two-view physical data, source-to-mechanism map and direct mechanism intervention labels.',
'N29_Future_Confirmation_Freeze_Gate':'Pre-registration only. No final held-out evaluation until code, candidate and statistics are frozen.',
'N30_Ancestor_Anchor_Hard_Negative_Fusion':'New proposed method: use ancestor-anchor environments as mechanism-specific weak negatives to suppress downstream false localization; identical LLR/no-LLR ablations.'
}
for filename,desc in EXPS.items():
    ex=filename.split('_')[0]
    title=filename.replace('_',' ')
    nb=nbformat.v4.new_notebook()
    nb['metadata']={'colab':{'provenance':[]},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
    nb.cells.append(nbformat.v4.new_markdown_cell(f'''# {title}\n\n**MICoRe-FUSE V4 post-review next studies — PAPER mode preset**\n\n{desc}\n\nThis notebook is standalone: it contains an exact compressed copy of the unchanged original V3 scientific core and the new developmental runner. No external cloning is necessary. Synthetic experiments use **new development-only seeds** and do not touch previous N11 frozen results. Results are saved as a ZIP with CSVs, figures, and a SHA-256 manifest.\n\n**Status:** N22–N26 and N30 are developmental experiments; N27 needs the real DoWhy dependency; N28 needs genuine paired physical data; N29 requires a method-freeze and is NOT a confirmatory runner.'''))
    nb.cells.append(nbformat.v4.new_code_cell('''# 1. Runtime prerequisites (CPU is sufficient)
import sys, subprocess, importlib.util
requirements={'numpy':'numpy','pandas':'pandas','scipy':'scipy','sklearn':'scikit-learn','matplotlib':'matplotlib'}
missing=[pkg for mod,pkg in requirements.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])
print('Core scientific dependencies ready.')'''))
    if ex=='N27':
        nb.cells.append(nbformat.v4.new_code_cell('''# 2. Install the actual external DoWhy-GCM library; DO NOT approximate its scores.
import sys, subprocess, importlib.util
for module, package in [('networkx','networkx'),('dowhy','dowhy')]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
print('DoWhy external baseline dependency available.')'''))
    nb.cells.append(nbformat.v4.new_code_cell(f'''# 3. Rehydrate exact auditable source code (bundle packaged on 2026-11-06)
import base64, io, zipfile, pathlib, hashlib
WORK_ROOT=pathlib.Path('/content/MICoRe_FUSE_NEXT') if pathlib.Path('/content').exists() else pathlib.Path.cwd()/'MICoRe_FUSE_NEXT'
WORK_ROOT.mkdir(parents=True,exist_ok=True)
PAYLOAD_B64 = '''+repr(payload)+'''
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD_B64))) as z:
    z.extractall(WORK_ROOT)
print('Original core SHA-256:',hashlib.sha256((WORK_ROOT/'core'/'micore_fuse_v3.py').read_bytes()).hexdigest())
print('Runner present:',(WORK_ROOT/'run_next.py').exists())'''))
    caution='''# N28 requires authentic physical observations matching the strict data contract.
# Place your mapping.csv, graph.csv and observations.csv in one folder.
REAL_DATA_DIR = ''  # e.g. '/content/drive/MyDrive/MICoRe/physical_dataset'
''' if ex=='N28' else ('''# N29 does not execute a new confirmatory test; this is only the freeze gate.
LOCK_JSON = '' # optional path to a detailed pre-registered candidate lock file
''' if ex=='N29' else '')
    nb.cells.append(nbformat.v4.new_code_cell('''# 4. Run the entire experiment in the chosen mode. PAPER is preselected.
RUN_MODE = 'PAPER'  # change to 'SMOKE' only to check basic execution quickly
AUTO_DOWNLOAD = True
'''+caution+f'''\nimport sys, subprocess, pathlib, json, shutil
EXPERIMENT = '{ex}'
OUTPUT_ROOT = WORK_ROOT / 'results'
cmd=[sys.executable,str(WORK_ROOT/'run_next.py'),'--experiment',EXPERIMENT,'--mode',RUN_MODE,'--out',str(OUTPUT_ROOT)]
'''+('''if REAL_DATA_DIR:cmd += ['--real-data-dir', REAL_DATA_DIR]
''' if ex=='N28' else '''if LOCK_JSON:cmd += ['--lock-json', LOCK_JSON]
''' if ex=='N29' else '')+'''print('Running:', EXPERIMENT, RUN_MODE, flush=True)
subprocess.run(cmd,check=True)
result_dir=OUTPUT_ROOT/EXPERIMENT
manifest=json.loads((result_dir/'manifest.json').read_text())
print(json.dumps(manifest['results'],indent=2))
output_archive=shutil.make_archive(str(WORK_ROOT/f'{EXPERIMENT}_{RUN_MODE}_RESULTS'),'zip',root_dir=OUTPUT_ROOT,base_dir=EXPERIMENT)
print('RESULTS ZIP:',output_archive)
if AUTO_DOWNLOAD:
    try:
        from google.colab import files
        files.download(output_archive)
    except ImportError:
        print('Not running on Colab; ZIP saved locally at',output_archive)'''))
    nb.cells.append(nbformat.v4.new_markdown_cell('''## Interpreting outputs

A full PAPER run produces *new developmental evidence*, **not** a second frozen N11 confirmation. The `.csv` files contain the underlying observations/metrics, the `.png` figures are descriptive, and `manifest.json` includes source SHA-256 hashes. New confirmatory claims require independent reserved seeds **after** choosing and freezing a method.\n\n**No fabricated external or physical data:** N27 cannot produce DoWhy numbers without the installed external library; N28 produces only `REAL_DATA_REQUIRED` until a physically valid source is supplied; N29 never produces confirmation by itself.'''))
    file=ROOT/'notebooks'/f'{filename}.ipynb'
    nbformat.write(nb,file)
    print(file.name,len(payload),file.stat().st_size)
