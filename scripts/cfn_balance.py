"""R233 training-only screen. No suffix updates or model exports."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,screen,digest,optimizer


def setup(arm):
    p,decode=build(233)
    if arm=="centered":
        return p,lambda w:dict(decode(w),centered=mx.array(1.))
    return p,decode


def grouped(p,scale):
    fields={k for k in p if k.startswith(("src","read","clock"))}
    ffn={k for k in p if k.startswith(("glu","down"))}
    a,b=[sum(p[k].size for k in part) for part in (fields,ffn)]
    assert (a,b)==(110640,405504)
    other=(1+(1-scale**2)*a/b)**.5
    rates={k:scale if k in fields else other if k in ffn else 1. for k in p}
    mult=mx.concatenate([mx.full((p[k].size,),rates[k]) for k in p])
    assert abs(mx.mean(mult**2).item()-1)<2e-6
    print("Field/FFN LR multipliers",scale,other,flush=True)
    return optimizer(p,mult)


def verify():
    p,_=build(233)
    m=mx.zeros(785104)
    args=(p,m,m,{k:mx.ones_like(v) for k,v in p.items()},mx.array(.01),mx.array(.1),mx.array(.001))
    base,u,v=optimizer(p)[0](*args)
    for scale in (.75,1.25):
        new,r,s=grouped(p,scale)[0](*args)
        assert mx.array_equal(r,u).item() and mx.array_equal(v,s).item()
        for k in p:
            factor=scale if k.startswith(("src","read","clock")) else (
                (1+(1-scale**2)*110640/405504)**.5 if k.startswith(("glu","down")) else 1.)
            assert mx.abs((new[k]-p[k])-factor*(base[k]-p[k])).max().item()<1e-6,k
    print("PASS matched rate RMS, Adam moment invariance and per-tensor steps",flush=True)


if __name__=="__main__":
    data=Path(sys.argv[1])
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    mx.set_cache_limit(48<<20)
    verify()
    idx=np.random.default_rng(247).integers(32,size=(10000,32))
    for arm in ("base","centered",.75,1.25):
        mx.clear_cache()
        opt=optimizer if isinstance(arm,str) else lambda p:grouped(p,arm)
        values=screen(arm,cache,setup,opt)
        if arm=="base":
            ref=values
        else:
            delta=(values-ref).reshape(32,4).mean(1)
            print(arm,"minus base",delta.mean(),"98.33%",
                  np.quantile(delta[idx].mean(1),[1/120,119/120]),"wins",sum(delta<0),flush=True)
