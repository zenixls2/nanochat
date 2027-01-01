"""Matched rotation order on the training stream. No model export."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import mlx.core as mx
from scripts.cfn182 import suffix
from scripts.cfn147 import cf,blocks,rate,predict,loss,adam_update
from scripts.srn_r93_control import schedule
from nanochat.cfn_wide import rotated_gate


def model(p,mode,wide):
    z=cf.expand(p,mode)
    z["rotated_gate" if wide else "roundtrip"]=mx.array(1.)
    return z


def check(mode):
    cf.check(mode,True)
    p=cf.initial(mode)
    assert sum(a.size for a in p.values())==122144
    mx.random.seed(187)
    for k in ("out","other","gateproj"):
        p[k]=.04*mx.random.normal(p[k].shape)
    x,_,y=cf.fixture()
    base=predict(cf.expand(p,mode),x)
    a=np.random.default_rng(187).normal(size=(32,384))
    r=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2.)
    silu=lambda u:u/(1+np.exp(-u))
    for wide in (False,True):
        ref=silu(a)
        if wide:
            ref=.5*(ref+(silu(a.reshape(-1,2)@r)@r.T).reshape(a.shape))
        np.testing.assert_allclose(np.asarray(rotated_gate(mx.array(a.astype("f")),wide)),ref,atol=1e-6)
        z=model(p,mode,wide)
        pr=predict(z,x)
        if wide:
            assert mx.max(mx.abs(pr-base)).item()>1e-6
        else:
            cf.compare(pr,base,6e-6,1e-4)
        alt=mx.concatenate([x[:29],(x[29:]+1)%1015])
        cf.compare(pr[:,:29],predict(z,alt)[:,:29],6e-6,0)
        def oracle(w):
            q=predict(model(w,mode,wide),x,"scan")
            return -mx.log(mx.take_along_axis(q,y.T[...,None],-1)).mean()
        l,g=mx.value_and_grad(lambda w:loss(model(w,mode,wide),x,y))(p)
        b,h=mx.value_and_grad(oracle)(p)
        cf.compare(l,b,2e-5,0)
        for k in p:
            cf.compare(g[k],h[k],8e-6,.003)
    print("PASS FP64 rotation, identity control, intervention, causal scan gradients",flush=True)


def run(cache,mode,docs,wide):
    p=cf.initial(mode)
    m={k:mx.zeros_like(v) for k,v in p.items()}
    v=m.copy()
    @mx.compile
    def step(w,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(lambda q:loss(model(q,mode,wide),x,y))(w)
        return l,*adam_update(w,m,v,g,rate(lr,True),c1,c2)
    start=time.monotonic()
    pending=None
    for i,(x,_,y) in enumerate(blocks(cache,0,48000,torch.Generator().manual_seed(83)),1):
        l,p,m,v=step(p,m,v,x,y,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,p,m,v)
        if pending is not None:
            assert np.isfinite(pending.item())
        pending=l
        if i%8000==0:
            print("wide",wide,"step",i,"train loss",l.item(),"seconds",time.monotonic()-start,flush=True)
    assert i==48000 and np.isfinite(l.item())
    z=model(p,mode,wide)
    get=mx.compile(lambda t:predict(z,t))
    rows=[]
    for batch in docs.reshape(19,36,64):
        y=mx.array(batch.T)
        x=mx.concatenate([mx.full((1,36),1015),y[:-1]])
        pr=get(x)
        if not rows:
            cf.compare(pr,predict(z,x),7e-5,6e-4)
            cf.compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
            cf.compare(pr[:,:31],get(mx.concatenate([x[:31],(x[31:]+11)%1015]))[:,:31],6e-6,0)
        rows.append(-np.log(np.asarray(mx.take_along_axis(pr,y.T[...,None],-1),float)).mean((1,2)))
    result=np.concatenate(rows)
    assert result.shape==(684,) and np.isfinite(result).all()
    print("wide",wide,"train suffix NLL",result.mean(),flush=True)
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    data=Path(sys.argv[1])
    mode=cf.partition(data,"r161")
    check(mode)
    docs=suffix(data,19,18)
    cache=data/"r93control/train.u16"
    base=run(cache,mode,docs,False)
    delta=run(cache,mode,docs,True)-base
    rng=np.random.default_rng(187)
    boot=np.concatenate([delta[rng.integers(684,size=(100,684))].mean(1) for _ in range(100)])
    print("wide minus control",delta.mean(),"95%",np.quantile(boot,[.025,.975]),"wins",(delta<0).sum())
