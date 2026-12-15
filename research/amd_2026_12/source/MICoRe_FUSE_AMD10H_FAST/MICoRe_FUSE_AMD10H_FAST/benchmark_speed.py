"""CPU-only microbenchmark of exact acquisition kernel; never scientific evidence."""
import json,time,statistics,platform,torch,numpy as np
from campaign import Model,pick,recurrent_prefix

def main():
    torch.set_num_threads(1);torch.manual_seed(11)
    model=Model(52,21,'gru').eval();x=torch.randn(64,20,52);m=torch.rand_like(x)>.4;paid=list(range(33,52))
    def run(cache):
        pre=recurrent_prefix(model,x,m) if cache else None
        return pick(model,x,m,paid,'entropy',np.random.default_rng(11),prefix=pre)
    a,b=run(False),run(True);torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
    times={}
    for name,cache in [('full_window',False),('cached_prefix',True)]:
        d=[]
        for _ in range(7):
            t=time.perf_counter();run(cache);d.append(time.perf_counter()-t)
        times[name]=statistics.median(d)
    print(json.dumps({'purpose':'CPU fixture only, not MI300X performance or benchmark evidence','torch':torch.__version__,'device':platform.machine(),'batch':64,'window':20,'channels':52,'candidates':19,'quadrature_points':3,'median_seconds':times,'speedup':times['full_window']/times['cached_prefix'],'max_abs_score_delta':float((a-b).abs().max())},indent=2))
if __name__=='__main__':main()
