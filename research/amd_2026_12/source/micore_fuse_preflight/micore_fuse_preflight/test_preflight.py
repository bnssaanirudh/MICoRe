from preflight import min_groups, probe_device, readiness
from scipy.stats import binom
import pytest

@pytest.mark.parametrize('k,h',[(k,h) for k in (1,3,10) for h in (0,1,2,3)])
def test_minimum_exact(k,h):
    n=min_groups(h,policies=k)
    assert binom.cdf(h,n,.05)<=.05/k+1e-14
    assert binom.cdf(h,n-1,.05)>.05/k-1e-14

def test_known_values():
    assert min_groups(0)==59
    assert min_groups(0,policies=10)==104

def test_missing_repo(tmp_path):
    assert not readiness(tmp_path)['passed']

def test_device():
    assert probe_device()['passed']

def test_amd_gate():
    import torch
    result=probe_device(True)
    if not (torch.version.hip and torch.cuda.is_available()):
        assert not result['amd_verified'] and 'error' in result
    else:
        assert result['amd_verified']
