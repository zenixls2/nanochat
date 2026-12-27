"""Matched ClimbMix training. No graph supervision here."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import torch
from nanochat.srn_fusion import FusionAdam,forward,loss,predict
from nanochat.srn_exits import logprob
from scripts.srn_r85 import verify,make,shifted,compare
from scripts.srn_r83 import main


def checks():
    verify()
    opt = FusionAdam(make(False))
    p = dict(opt.params)
    assert sum(t.size for t in p.values())==122002
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    p["path"] = .18*mx.cos(mx.arange(64).reshape(32,2))
    p["depth_w"] = .2*mx.cos(mx.arange(128).reshape(32,4))
    x,_,y = shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(88)))
    ds = mx.array([[1,4],[3,2],[4,1],[2,3]])
    def oracle(w):
        return -sum(logprob(r,z,y[t:t+16]).sum()
                    for t,r,z,_ in forward(w,x,ds,explicit=True))/y.size
    v,g = opt.grad(p,x,ds,y,4)
    ref,b = mx.value_and_grad(oracle)(p)
    compare(v,ref,2e-5,0)
    for k in g:
        compare(g[k],b[k],5e-6,2e-3)
    for k in ("depth_w","path","out","memory2"):
        assert mx.abs(g[k]).max().item()>1e-10
    pr = predict(p,x)
    compare(pr.sum(-1),mx.ones(pr.shape[:-1]),3e-6,0)
    compare(pr[:,:35],predict(p,mx.concatenate([x[:35],(x[35:]+47)%1015]))[:,:35],2e-6,0)
    assert mx.abs(pr-predict(p,x,0.)).max().item()>1e-8
    nll = -mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean()
    compare(nll,loss(p,x,mx.full((4,2),4),y,4),2e-5,0)
    print("PASS R88 explicit pairs, gradients, causal suffix, normalized readout and Metal replay",flush=True)


def evaluate(p,val,d,size):
    gain = {1:0.,3:.125,4:-.125}[d]
    f = mx.compile(lambda x,y:loss(p,x,mx.full((4,x.shape[1]),4),y,4,gain)*y.size)
    bits = sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/np.log(2)
    score = bits/262007
    return score,None


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),optimizer=FusionAdam,
         verify_model=checks,evaluate=evaluate,conditions=(3,1,4))
