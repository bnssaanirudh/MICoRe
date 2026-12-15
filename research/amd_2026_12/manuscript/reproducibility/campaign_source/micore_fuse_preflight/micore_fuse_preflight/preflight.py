#!/usr/bin/env python3
"""Engineering preflight only; does not authorize training or certify risk."""
import argparse, json, math, pathlib, subprocess, sys, time
from scipy.stats import binom


def min_groups(harms, target=.05, confidence=.95, policies=1):
    if not isinstance(harms,int) or harms<0 or not isinstance(policies,int) or policies<1 or not 0<target<1 or not 0<confidence<1:
        raise ValueError('invalid planning parameters')
    delta=(1-confidence)/policies
    lo=harms; hi=max(1,lo+1)
    while binom.cdf(harms,hi,target)>delta:
        hi*=2
    while hi-lo>1:
        mid=(hi+lo)//2
        if binom.cdf(harms,mid,target)<=delta: hi=mid
        else: lo=mid
    return hi


def probe_device(require_amd=False):
    import torch
    hip=torch.version.hip
    gpu=torch.cuda.is_available()
    device='cuda' if gpu else 'cpu'
    result={'torch':torch.__version__,'hip':hip,'gpu_available':gpu,'device':device,'amd_verified':False}
    if require_amd and not (hip and gpu):
        result['error']='AMD ROCm GPU unavailable; refusing CPU fallback'
        return result
    if gpu:
        result['name']=torch.cuda.get_device_name(0)
        result['total_memory_bytes']=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(123)
    # Fixed engineering input; compare FP32 result against independent CPU reference.
    x=torch.randn(128,64); w=torch.randn(64,32)
    ref=x@w
    start=time.perf_counter()
    a=x.to(device).requires_grad_(); b=w.to(device).requires_grad_()
    y=a@b; y.square().mean().backward()
    if gpu: torch.cuda.synchronize()
    result.update(seconds=time.perf_counter()-start, max_abs_error=float((y.detach().cpu()-ref).abs().max()), forward_close=bool(torch.allclose(y.detach().cpu(),ref,rtol=1e-3,atol=1e-4)), gradients_finite=bool(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()))
    result['passed']=result['forward_close'] and result['gradients_finite']
    if gpu: result['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    result['amd_verified']=bool(hip and gpu and result['passed'])
    return result


def readiness(repo):
    p=repo/'tools'/'check_extension_readiness.py'
    if not p.is_file(): return {'passed':False,'error':'Repository readiness CLI not found'}
    run=subprocess.run([sys.executable,str(p)],cwd=repo,capture_output=True,text=True)
    # Even a zero exit code cannot replace explicit review of the frozen protocol.
    return {'passed':run.returncode==0,'exit_code':run.returncode,'stdout':run.stdout[-16000:],'stderr':run.stderr[-4000:]}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',type=pathlib.Path); p.add_argument('--require-amd',action='store_true'); p.add_argument('--output',type=pathlib.Path,required=True); args=p.parse_args()
    device=probe_device(args.require_amd)
    report={'engineering_only':True,'training_authorized':False,'risk_certificate_issued':False,'device':device,'readiness':readiness(args.repo.resolve()) if args.repo else {'passed':False,'error':'No repository supplied'},'calibration_plan':[{'policies':k,'harms':h,'minimum_independent_groups':min_groups(h,policies=k)} for k in (1,3,10) for h in (0,1,2,3)]}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
    return 0 if device.get('passed') and report['readiness']['passed'] else 2

if __name__=='__main__': raise SystemExit(main())
