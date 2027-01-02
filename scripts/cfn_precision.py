"""Fixed R233 inference: paired FP32 reductions, no training or model exports."""
from pathlib import Path
import sys
from time import perf_counter
import mlx.core as mx
import numpy as np
from scripts.cfn229 import build,check,predict,batches,digest
from scripts.srn_r96_paired import validation,report,shifted
from nanochat.cfn_phase48 import fused
from nanochat.cfn_wide import read


def main(data):
    mx.set_cache_limit(48<<20)
    template,decode=build(233)
    check(template,decode)
    src=data/"r236a/exits.npz"
    cache=data/"r93control/train.u16"
    assert digest(src)=="c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    raw=mx.load(str(src))
    assert {k:(v.shape,v.dtype) for k,v in raw.items()}=={k:(v.shape,v.dtype) for k,v in template.items()}
    w=decode(raw)
    z=mx.array(np.random.default_rng(233).standard_normal((2,64,288)).astype("f"))
    c=w["clock1"]
    np.testing.assert_allclose(np.asarray(fused(z,c)),np.asarray(read(z,c,"scan","selective")),
                               atol=1e-4,rtol=1e-4)
    paths=(mx.compile(lambda p,x:predict(p,x)),mx.compile(lambda p,x:predict(p,x,"fused48")))
    x,y=next(batches(cache))
    assert mx.array_equal(x[1:],y[:-1]).item()
    for f in paths:
        q=f(w,x)
        for cut in (1,17,32,63):
            alt=mx.concatenate([x[:cut],(x[cut:]+31)%1015])
            assert mx.abs(f(w,alt)[:,:cut]-q[:,:cut]).max().item()<1e-5
        for key in ("E","read1","src3"):
            assert mx.abs(q-f(dict(w,**{key:mx.zeros_like(w[key])}),x)).max().item()>1e-5
    print("PASS scan, causal, weight interventions",flush=True)
    for size in (1,32):
        a=x[:,:size]
        times=[[],[]]
        for i in range(36):
            for j in (i%2,1-i%2):
                mx.synchronize()
                start=perf_counter()
                for _ in range(16):
                    mx.async_eval(paths[j](w,a))
                mx.synchronize()
                if i>=4:
                    times[j].append((perf_counter()-start)/16)
        ratios=np.divide(*times)
        print("batch",size,"median full forward ms",1000*np.median(times,axis=1),
              "paired speed",np.median(ratios),"wins",sum(ratios>1),flush=True)
    val,lengths=validation(data)
    bits=[]
    flips=0
    peak=0.
    for batch in val.split(32):
        x,_,y=shifted(batch)
        a,b=[f(w,x) for f in paths]
        for q in (a,b):
            assert mx.isfinite(q).all().item() and q.min().item()>=0 and mx.abs(q.sum(-1)-1).max().item()<1e-5
        flips+=(a.argmax(-1)!=b.argmax(-1)).sum().item()
        peak=max(peak,.5*mx.abs(a-b).sum(-1).max().item())
        bits.append([np.asarray(-mx.log2(mx.take_along_axis(q,y.T[...,None],-1)[...,0]),float) for q in (a,b)])
    a,b=np.concatenate(bits,axis=1)
    assert a.shape==b.shape==lengths.shape and np.isfinite([a,b]).all()
    assert abs(a.sum()/262007-1.8455742108277517)<2e-6
    print("BPB reference/fused",a.sum()/262007,b.sum()/262007,"flips",flips,"max TV",peak)
    report(b-a,lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]))
