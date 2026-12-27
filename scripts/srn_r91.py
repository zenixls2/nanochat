"""Matched R91 with scalar memory and shared planar rotation."""
from pathlib import Path
import sys
import math
import mlx.core as mx
import torch
from nanochat.srn_exits import rotate,norm
from scripts.srn_r90 import Radial,verify as previous,main,make,shifted,compare,forward,logprob,predict,loss


class Memory(Radial):
    def __init__(self,net):
        super().__init__(net)
        for tree in (self.params,self.m,self.v):
            tree.update(innovation=mx.zeros((32,1)),turn=mx.zeros((16,)),centers=mx.zeros((5,)))


def variant(p,d):
    if d==3:
        return p
    w = dict(p)
    if d in (1,2):
        w["radius_qk"] = p["radius_qk"]*((mx.arange(16)<8) if d==2 else (mx.arange(16)>=8))
    else:
        k = {0:"radius_out",4:"innovation",5:"turn"}[d]
        w[k] = mx.zeros_like(p[k])
    return w


def verify():
    previous()
    opt = Memory(make(False))
    p = dict(opt.params)
    assert sum(a.size for a in p.values())==122104
    for k in ("out","other","turn","innovation","radius_qk","radius_out","centers"):
        a = p[k]
        p[k] = (.06 if a.size>32 else .17)*mx.sin(mx.arange(a.size).reshape(a.shape)+a.size)
    p["other"] = -.7*p["out"]
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(91)))
    ds = mx.array([[1,2,3],[4,1,3],[2,3,4],[4,4,4]])
    def oracle(w):
        return -sum(logprob(r,z,y[t:t+16]).sum() for t,r,z,_ in
                    forward(w,x,ds,explicit=True))/y.size
    l,g = opt.grad(p,x,ds,y,4)
    ref,b = mx.value_and_grad(oracle)(p)
    compare(l,ref,2e-5,0)
    for k in g:
        compare(g[k],b[k],5e-6,3e-3)
    for k in ("innovation","turn","centers","radius_qk","radius_out"):
        assert mx.abs(g[k]).max().item()>1e-10
    trace = []
    list(forward(p,x,ds,trace=trace))
    for j,(h,_,q,_,anchor,_,ell,end) in enumerate(trace):
        base = trace[j-1][-1] if j%4 else .5*mx.log(mx.mean(h*h,-1,keepdims=True)+1e-5)
        compare(base,ell,2e-6,0)
        compare(end,base+norm(h)@p["innovation"]/math.sqrt(32),2e-6,0)
        compare(q,(norm(h)@p["memory2"])[...,:8]+.25*(ell-p["centers"][j%4])*p["radius_qk"][:8],2e-6,0)
        compare(rotate(rotate(h,p["turn"]),-p["turn"]),h,2e-5,1e-5)
        assert anchor is trace[j//4*4][4]
    for d in range(6):
        w = variant(p,d)
        pr = predict(w,x)
        compare(pr.sum(-1),mx.ones((3,64)),3e-6,0)
        alt = mx.concatenate([x[:35],(x[35:]+37)%1015])
        compare(pr[:,:35],predict(w,alt)[:,:35],3e-6,0)
        compare(-mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean(),
                loss(w,x,mx.full((4,3),4),y,4),2e-5,0)
    print("PASS R91 inverse, scalar carry, gradients, immutable evidence, six causal replays",flush=True)


def evaluate(p,val,d,size):
    w = variant(p,d)
    f = mx.compile(lambda x,y:loss(w,x,mx.full((4,x.shape[1]),4),y,4)*y.size)
    return sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/(math.log(2)*262007),None


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),optimizer=Memory,
         verify_model=verify,evaluate=evaluate,conditions=(3,1,2,0,4,5))
