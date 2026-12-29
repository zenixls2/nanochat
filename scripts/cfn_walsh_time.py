"""Training-only paired timing; no checkpoints written or validation read."""
from pathlib import Path
import sys
import time
import numpy as np
import mlx.core as mx
import torch
from scripts.cfn107 import check,initial,expand,compare,predict
from scripts.srn_r93_control import blocks,digest,schedule
from nanochat.cfn_grouped import rate,adam_update,loss
from nanochat.cfn_walsh_metal import expand_fast


def build(transform):
    @mx.compile
    def update(p,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(lambda w:loss(transform(w),x,y))(p)
        return l,*adam_update(p,m,v,g,rate(lr,True),c1,c2)
    return update


def bench(mode,batches):
    check(mode,True)
    p=initial(mode)
    def ordinary(w):
        return expand(w,mode)
    x,y,*_=batches[0]
    mx.random.seed(117)
    test={k:v+.03*mx.random.normal(v.shape) for k,v in p.items()}
    a,b=ordinary(test),expand_fast(test)
    assert a.keys()==b.keys()
    for k in a:
        compare(a[k],b[k],1e-7,1e-6)
    prob=predict(b,x)
    compare(prob,predict(a,x),5e-6,1e-4)
    alt=mx.concatenate([x[:29],(x[29:]+47)%1015])
    compare(prob[:,:29],predict(b,alt)[:,:29],5e-6,0)
    def grad(f):
        return mx.value_and_grad(lambda w:loss(f(w),x,y))(test)
    l,g=grad(ordinary)
    r,h=grad(expand_fast)
    compare(l,r,2e-5,0)
    for k in p:
        compare(g[k],h[k],8e-6,3e-3)
        assert mx.max(mx.abs(h[k])).item()>0,k
    print("PASS",mode,"all Metal maps, causal forward, loss, VJP",flush=True)
    steps=[build(f) for f in (ordinary,expand_fast)]
    zero={k:mx.zeros_like(v) for k,v in p.items()}
    mx.eval(p,zero)
    times=[[],[]]
    for i in range(7):
        for j in (i%2,1-i%2):
            w,m,v=p,zero,zero
            prev=None
            start=time.perf_counter()
            for batch in batches:
                value,w,m,v=steps[j](w,m,v,*batch)
                mx.async_eval(value,w,m,v)
                if prev is not None:
                    assert np.isfinite(prev.item())
                prev=value
            mx.eval(value,w,m,v)
            elapsed=time.perf_counter()-start
            assert np.isfinite(value.item())
            if i:
                times[j].append(elapsed)
    ms=1000*np.array(times)/len(batches)
    print(mode,"paired ms/update regular and Metal",ms.round(3),
          "median",np.median(ms,axis=1),"median paired speedup",np.median(ms[0]/ms[1]),flush=True)


if __name__=="__main__":
    mx.set_cache_limit(48<<20)
    cache=Path(sys.argv[1])/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    batches=[]
    for i,(x,_,y) in enumerate(blocks(cache,0,64,torch.Generator().manual_seed(107)),1):
        assert mx.array_equal(x[1:],y[:-1]).item() and mx.all(x[0]==1015).item()
        batches.append((x,y,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i)))
    mx.eval(batches)
    for mode in ("walsh","compact"):
        bench(mode,batches)
