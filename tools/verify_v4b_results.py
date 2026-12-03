"""Verify saved V4B prediction integrity and AP without rerunning training."""
from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np
from sklearn.metrics import average_precision_score

root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'archives/MICoRe_FUSE_V4B_Results.zip') as z:
    result=json.loads(z.read('physical/chamber_pilot/result.json'))
    raw=z.read('physical/chamber_pilot/predictions.npz')
    assert hashlib.sha256(raw).hexdigest()==result['predictions_sha256']
    split=json.loads(z.read('physical/chamber_pilot/split_audit.json'))
    gate=json.loads(z.read('evidence_gate.json'))
    with np.load(io.BytesIO(raw),allow_pickle=False) as p:
        assert not set(p['train_idx']).intersection(p['test_idx'])
        for row in result['rows']:
            score=p[row['method']]
            assert score.shape==p['truth'].shape and np.isfinite(score).all()
            value=float(average_precision_score(p['truth'].ravel(),score.ravel()))
            assert np.isclose(value,row['target_ap'],rtol=1e-10,atol=1e-12)
            print(row['method'],value)
    print('Saved prediction hash and nine AP scores verified.')
    print('Independent-run validation:',split['independent_run_validation'])
    print('Journal-ready:',gate['journal_ready'])
