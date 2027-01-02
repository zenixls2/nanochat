"""Matched R233 FFN screen, training shard only."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,screen,digest
from nanochat.cfn_wide import feed,norm


def setup(arm):
    p,decode=build(233)
    if arm=="base":
        return p,decode
    assert arm in ("zero","coupled")
    for s in "0123":
        a,b=mx.split(p["glu"+s],2,1)
        p["glu"+s]=mx.concatenate([a[:,::2],b[:,::2],a[:,1::2],b[:,1::2]],1)
        d=p["down"+s]
        p["down"+s]=mx.concatenate([d[::2],d[1::2]],0)
    return p,lambda w:dict(decode(w),packed=mx.array(1.),cascade=mx.array(.25 if arm=="coupled" else 0.))


def verify():
    p,_=setup("base")
    h=mx.array(np.random.default_rng(245).normal(size=(2,64,96)).astype("f"))
    for arm in ("zero","coupled"):
        raw,decode=setup(arm)
        w=decode(raw)
        for k in p:
            if not k.startswith(("glu","down")):
                assert mx.array_equal(p[k],raw[k]).item()
        for s in "0123":
            def ref(t):
                x=norm(t)
                def part(a,i):
                    g,v=mx.split(a@p["glu"+s],2,-1)
                    return (g*mx.sigmoid(g)*v)[...,i::2]@p["down"+s][i::2]
                y=part(x,0)
                return y+part(x if arm=="zero" else x+.25*y,1)
            f=lambda t:feed(w,t,s,None)
            def grad(fn):
                return mx.grad(lambda t:mx.square(fn(t)).sum())(h)
            for a,b in [(f(h),ref(h)),(grad(f),grad(ref))]:
                np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=2e-5,rtol=2e-4)
            delta=mx.abs(f(h)-feed(p,h,s,None)).max().item()
            assert delta<2e-5 if arm=="zero" else delta>1e-5
    print("PASS parity packing, input gradients and coupling intervention",flush=True)


if __name__=="__main__":
    data=Path(sys.argv[1])
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    mx.set_cache_limit(48<<20)
    verify()
    scores={}
    for arm in ("base","zero","coupled"):
        mx.clear_cache()
        scores[arm]=screen(arm,cache,setup)
    idx=np.random.default_rng(245).integers(32,size=(10000,32))
    for arm in ("base","zero"):
        d=(scores["coupled"]-scores[arm]).reshape(32,4).mean(1)
        print("coupled minus",arm,d.mean(),"97.5%",np.quantile(d[idx].mean(1),[.0125,.9875]),
              "wins",sum(d<0),"/32")
