"""R98 guarded from-scratch ClimbMix training and readout checks."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import torch
from scripts.srn_r97 import model as setup,train,shifted,compare,probabilities as baseline
from nanochat.srn_compat import probabilities,loss


def model():
    net = setup("entry")
    for tree in (net.params,net.m,net.v):
        del tree["lift"],tree["feedback"]
        tree["compat"] = mx.zeros((4,4,4))
        tree["decoder"] = mx.zeros((32,4))
    net.params["decoder"] = mx.array(np.random.default_rng(98).normal(0,.1,(32,4)).astype("f"))
    assert sum(t.size for t in net.params.values())==122775
    net.grad = mx.value_and_grad(lambda p,x,ds,y,d:loss(p,x,y))
    return net


def check():
    net = model()
    mx.random.seed(98)
    x,ds,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(98)))
    p = dict(net.params,out=.05*mx.random.normal((32,32)),other=.05*mx.random.normal((32,32)))
    base = baseline(p,x,"plain")
    compare(probabilities(p,x),base,3e-6,1e-4)
    _,g = net.grad(p,x,ds,y,4)
    assert mx.abs(g["compat"]).max().item()>1e-10
    for k in ("decoder","init_b","latent","edges","bias_b"):
        assert mx.abs(g[k]).max().item()==0.
    p["compat"] = mx.random.normal((4,4,4))
    trace = []
    prob = probabilities(p,x,"metal",trace)
    assert len(trace)==20 and mx.max(mx.abs(prob-base)).item()>1e-8
    for b,c,w in trace:
        for a in (b,c,w):
            compare(a.sum(-1),mx.ones_like(a[...,0]),3e-6,0)
            assert a.min().item()>=0
    for mode in ("metal","product","uniform","ref"):
        q = probabilities(p,x,mode)
        compare(q.sum(-1),mx.ones_like(q[...,0]),4e-6,0)
        for cut in (3,16,35,54):
            alt = mx.concatenate([x[:cut],(x[cut:]+47)%1015])
            compare(q[:,:cut],probabilities(p,alt,mode)[:,:cut],3e-6,0)
        if mode=="ref":
            compare(prob,q,3e-6,1e-4)
    def ref(w):
        return -mx.log(mx.take_along_axis(probabilities(w,x,"ref"),y.T[...,None],-1)).mean()
    l,g = net.grad(p,x,ds,y,4)
    v,h = mx.value_and_grad(ref)(p)
    compare(l,v,2e-5,0)
    for k in g:
        compare(g[k],h[k],6e-6,3e-3)
    for k in ("decoder","init_b","latent","edges","bias_b","compat"):
        assert mx.abs(g[k]).max().item()>1e-12
    print("PASS R98 neutral and active gradients, causal, normalization, Metal parity",flush=True)


def score(p,val,d,n):
    @mx.compile
    def bits(x,y):
        return -mx.log2(mx.take_along_axis(probabilities(p,x),y.T[...,None],-1)).sum()
    return sum(bits(x,y).item() for x,_,y in map(shifted,val.split(32)))/262007,None


if __name__=="__main__":
    train(Path(sys.argv[1]),Path(sys.argv[2]),model,check,48000,score)
