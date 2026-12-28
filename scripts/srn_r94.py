"""Paired R93 no-turn training benchmark; no validation targets in the timed loop."""
from pathlib import Path
import sys
import time
import math
import torch
import mlx.core as mx
from nanochat.srn_metal import reads,glu
from nanochat.srn_lastkv_fast import reads as reference
from nanochat.srn_fusion import forward,loss
from scripts.srn_r93_control import check,control,compare,blocks,telemetry,digest,schedule,shifted


def fast(p,x,ds,y,d,mode=True):
    return loss({k:v for k,v in p.items() if k!="turn"},x,ds,y,d,metal=mode)


def build(mode=True):
    net = control()
    net.grad = mx.value_and_grad(lambda p,x,ds,y,d:fast(p,x,ds,y,d,mode))
    return net


def verify(mode=True):
    check()
    mx.random.seed(94)
    for n in (16,32,48,64):
        lag = mx.arange(n-16,n)[:,None]-mx.arange(n)
        p = [mx.random.normal(shape) for shape in ((3,16,8),(3,n,40),(48,),(12,))]
        g = mx.random.normal((3,32,32))
        def test(fn):
            def f(arr):
                return (fn(arr[0],arr[1],lag,*arr[2:])*g).sum()
            return mx.value_and_grad(f)(p)
        compare(reads(*p[:2],lag,*p[2:]),reference(*p[:2],lag,*p[2:]),3e-6,2e-5)
        _,a = test(reads)
        _,b = test(reference)
        for v,w in zip(a,b,strict=True):
            compare(v,w,2e-5,2e-4)
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(94)))
    ds = mx.array([[1,2,4],[4,3,1],[2,4,3],[1,1,1]])
    if mode=="glu":
        a = mx.random.normal((3,16,670))*5
        gate = mx.random.normal((3,16,335))
        def ref(v):
            u,b = mx.split(v,2,-1)
            return u*mx.sigmoid(u)*b
        compare(glu(a),ref(a),4e-5,2e-5)
        compare(mx.grad(lambda v:(glu(v)*gate).sum())(a),
                mx.grad(lambda v:(ref(v)*gate).sum())(a),2e-5,2e-5)
    opt = build(mode)
    p = dict(opt.params)
    for name in ("out","other","radius_qk","radius_out","centers"):
        p[name] = .08*mx.random.normal(p[name].shape)
    def probabilities(ids):
        return mx.concatenate([(a[...,None]*mx.softmax(z,-1)).sum(-2)
            for _,a,z,_ in forward(p,ids,ds,metal=mode)],1)
    prob = probabilities(x)
    compare(prob.sum(-1),mx.ones((3,64)),3e-6,0)
    compare(prob[:,:37],probabilities(mx.concatenate([x[:37],(x[37:]+17)%1015]))[:,:37],3e-6,0)
    l,g = opt.grad(p,x,ds,y,4)
    b,h = control().grad(p,x,ds,y,4)
    compare(l,b,2e-5,0)
    compare(l,-mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).mean(),2e-5,0)
    for k in g:
        compare(g[k],h[k],6e-6,3e-3)
    print("PASS R94 causal, normalization, target replay, dual-window VJP, full gradient",flush=True)


def bench(data,mode,combined=False,custom=None):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    assert mx.default_device().type==mx.gpu
    if custom:
        custom[0]()
    else:
        verify(mode)
    cache = data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    nets = custom[1]() if custom else [control() if mode is True or combined else build(),build(mode)]
    print("comparison",("R94","wave") if custom else
          ("base" if mode is True or combined else "attention",
           "attention" if mode is True else "attention+glu"),flush=True)
    for k,v in nets[0].params.items():
        assert mx.array_equal(v,nets[1].params[k]).item()
    steps = [net.build(4) for net in nets]
    rng = [torch.Generator().manual_seed(83) for _ in nets]
    totals = [0.,0.]
    for part,j in enumerate((0,1,1,0,0,1,1,0,0,1)):
        first = (part//2)*96
        net = nets[j]
        start = time.monotonic()
        prev = None
        for i,(x,ds,y) in enumerate(blocks(cache,first,first+96,rng[j]),first+1):
            l,net.params,net.m,net.v = steps[j](net.params,net.m,net.v,x,ds,y,
                mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            mx.async_eval(l,net.params,net.m,net.v)
            if prev is not None:
                assert math.isfinite(prev.item())
            prev = l
        mx.eval(net.params,net.m,net.v)
        elapsed = time.monotonic()-start
        if first:
            totals[j] += elapsed
        assert math.isfinite(l.item()) and mx.abs(net.params["turn"]).max().item()==0
        print(i,("base","metal")[j],round(96*2048/elapsed),l.item(),telemetry(),flush=True)
    print("warm tok/s",*[round(384*2048/t) for t in totals],"ratio",totals[0]/totals[1])


if __name__=="__main__":
    data,out = map(Path,sys.argv[1:])
    if out.name in ("r94pilot","r94full"):
        from scripts.srn_r93_control import train
        train(data,out,lambda:build("glu"),lambda:verify("glu"),
              1024 if out.name=="r94pilot" else 48000)
    else:
        bench(data,True if out.name=="r94bench" else "glu",out.name=="r94combined")
