"""Resolve the lexical contrast of R147 on the identical training stream."""
from pathlib import Path
import gc
import json
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn147 as study
from scripts.cfn147 import cf,loss,predict,digest


TABLE=("head","E","Eproj")


def setup(mode,arm,raw):
    if arm in "AF":
        return study.setup(mode,0 if arm=="A" else 8,raw)
    dense_in=arm in "CE"
    dense_out=arm in "DE"
    e=cf.expand(raw,mode)["E"]
    dummy={k:mx.zeros_like(raw[k]) for k in TABLE}
    p=raw.copy()
    if dense_in:
        for k in TABLE:
            del p[k]
        p["input"]=e
    if dense_out:
        p["output"]=mx.array(np.array(e,copy=True))
    else:
        for k in TABLE:
            p["emit_"+k]=mx.array(np.array(raw[k],copy=True))
    def unpack(w):
        z=cf.expand({**dummy,**w},mode)
        if dense_in:
            z["E"]=w["input"]
        if dense_out:
            z["decoder"]=w["output"]
        else:
            z["decoder"]=cf.expand({**w,**{k:w["emit_"+k] for k in TABLE}},mode)["E"]
        return z
    return p,unpack


def check(mode):
    cf.check(mode,True)
    raw=cf.initial(mode)
    mx.random.seed(151)
    for k in ("out","other","gateproj"):
        raw[k]=.12*mx.random.normal(raw[k].shape)
    x,_,y=cf.fixture()
    base=cf.expand(raw,mode)
    for arm,n in zip("ABCDEF",(122144,166944,220448,220448,273952,290080)):
        p,f=setup(mode,arm,raw)
        assert sum(a.size for a in p.values())==n
        z=f(p)
        for k in base:
            assert mx.array_equal(z[k],base[k]).item()
        if arm!="A":
            assert mx.array_equal(z["decoder"],base["E"]).item()
            for k,other in (("input" if arm in "CEF" else "head","decoder"),
                            ("output" if arm in "DE" else "decoder" if arm=="F" else "emit_head","E")):
                if arm=="F" and k=="input":
                    k="E"
                alt=f(dict(p,**{k:p[k]+.1}))
                assert mx.array_equal(alt[other],z[other]).item()
                target="E" if other=="decoder" else "decoder"
                assert mx.max(mx.abs(alt[target]-z[target])).item()>.09
        pr=predict(z,x)
        cf.compare(pr,predict(base,x),1e-6,0)
        cf.compare(pr[:,:29],predict(z,mx.concatenate([x[:29],(x[29:]+3)%1015]))[:,:29],6e-6,0)
        def ref(w):
            return -mx.log(mx.take_along_axis(predict(f(w),x,"scan"),y.T[...,None],-1)).mean()
        a,g=mx.value_and_grad(lambda w:loss(f(w),x,y))(p)
        b,h=mx.value_and_grad(ref)(p)
        cf.compare(a,b,2e-5,0)
        for k in p:
            cf.compare(g[k],h[k],8e-6,3e-3)
            assert mx.abs(g[k]).max().item()>0,k
        if arm=="A":
            tied=g
        if arm=="B":
            for k in TABLE:
                cf.compare(tied[k],g[k]+g["emit_"+k],8e-6,3e-3)
        print("PASS lexical",arm,n,"initial equality, isolation, causality, gradients",flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    mode=cf.partition(data,"r140")
    cache=data/"r93control/train.u16"
    bpe=data/"r104full/bpe.json"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(v)) for v in json.loads(bpe.read_text())])
    assert len(sizes)==1015 and study.CUT==47488
    check(mode)
    rows={}
    for arm in "ABCDEF":
        rows[arm]=study.run(mode,arm,cache,sizes,setup)
        assert np.array_equal(rows[arm][:,1],rows["A"][:,1])
        gc.collect()
        mx.clear_cache()
    idx=np.random.default_rng(147).integers(64,size=(10000,64))
    n=rows["A"][:,1]
    for pair in ("AB","BC","DE","BD","CE","EF","AF"):
        a,b=pair
        d=rows[a][:,0]-rows[b][:,0]
        q=.025/6 if pair!="AF" else .025
        print(pair,"suffix BPB gain",d.sum()/n.sum(),
              np.quantile(d[idx].sum(1)/n[idx].sum(1),[q,1-q]),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
