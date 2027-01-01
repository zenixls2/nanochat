"""R131 output-only capacity screen, never load validation or export weights."""
import gc
import json
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn131, cfn147 as study
from nanochat.cfn_wide import heads, loss, predict


KEYS=("decoder","out","other")
ARMS=("native40","padded40","free96")


def setup(mode,arm,unused):
    assert mode=="xor8" and arm in ARMS
    p=cfn131.initial()
    if arm=="native40":
        return p,lambda w:w
    extra=np.random.default_rng(212).normal(0,.1,(1024,56)).astype("f")
    extension={"decoder":mx.array(extra),"out":mx.zeros((96,56)),"other":mx.zeros((96,56))}
    if arm=="free96":
        p.update({"extra_"+k:v for k,v in extension.items()})
    def unpack(w):
        z=w.copy()
        for k in KEYS:
            a=z.pop("extra_"+k) if arm=="free96" else extension[k]
            z[k]=mx.concatenate([w[k],a],axis=1)
        return z
    return p,unpack


def check():
    cfn131.check()
    x,_,y=study.cf.fixture()
    rng=np.random.default_rng(2121)
    probe={k:mx.array(rng.normal(0,.04,(96,40)).astype("f")) for k in KEYS[1:]}
    for arm in ARMS:
        p,f=setup("xor8",arm,None)
        assert sum(a.size for a in p.values())==(785104 if arm=="free96" else 717008)
        assert all(a.dtype==mx.float32 for a in p.values())
        if arm=="native40":
            base=p.copy()
        assert all(mx.array_equal(p[k],v).item() for k,v in base.items())
        def objective(w):
            return loss(f(w),x,y)
        def slow(w):
            pr=predict(f(w),x,"scan")
            return -mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean()
        for nonzero in (False,True):
            w={**p,**probe} if nonzero else p
            a,g=mx.value_and_grad(objective)(w)
            z=f(w)
            assert mx.array_equal(z["E"],base["E"]).item()
            study.cf.compare(heads(z,x)[1],heads({k:w[k] for k in base},x)[1],1e-5,1e-5)
            b,h=mx.value_and_grad(loss)({k:w[k] for k in base},x,y)
            study.cf.compare(a,b,2e-5,0)
            for k in base:
                study.cf.compare(g[k],h[k],8e-6,3e-3)
            if arm=="free96":
                assert mx.max(mx.abs(g["extra_decoder"])).item()==0
                for k in KEYS[1:]:
                    assert mx.max(mx.abs(g["extra_"+k])).item()>0
        if arm=="free96":
            w={**w,**{"extra_"+k:-.01*g["extra_"+k] for k in KEYS[1:]}}
        a,g=mx.value_and_grad(objective)(w)
        b,h=mx.value_and_grad(slow)(w)
        study.cf.compare(a,b,2e-5,0)
        for k in w:
            study.cf.compare(g[k],h[k],8e-6,3e-3)
            assert mx.max(mx.abs(g[k])).item()>0,k
        changed=mx.concatenate([x[:31],(x[31:]+77)%1015])
        study.cf.compare(predict(f(w),x)[:,:31],predict(f(w),changed)[:,:31],6e-6,0)
        print("PASS",arm,"old coordinates, logits, gradients, scan and causal cuts",flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    bpe=data/"r104full/bpe.json"
    assert study.digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert study.digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(s)) for s in json.loads(bpe.read_text())])
    assert len(sizes)==1015 and study.CUT==47488
    check()
    rows=[]
    for arm in ARMS:
        gc.collect()
        mx.clear_cache()
        row=study.run("xor8",arm,cache,sizes,setup)
        rows.append(row)
        print(arm,"suffix BPB",row[:,0].sum()/row[:,1].sum(),flush=True)
    n=rows[0][:,1]
    assert n.min()>0 and all(np.array_equal(r[:,1],n) for r in rows)
    idx=np.random.default_rng(212).integers(64,size=(20000,64))
    for i,j in ((1,0),(2,1)):
        d=rows[i][:,0]-rows[j][:,0]
        ci=np.quantile(d[idx].sum(1)/n[idx].sum(1),[.0125,.9875])
        print(ARMS[i],"-",ARMS[j],d.sum()/n.sum(),"97.5%",ci,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
