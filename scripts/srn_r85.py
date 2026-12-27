"""Matched training and diagnostics for constrained latent depth."""
from pathlib import Path
import math
import sys
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_depth_mix import (DepthAdam, FLOOR, forward, predict,
                                    objective, project_scores)
from nanochat.srn_exits import logprob
from nanochat.srn_paths import exits
from scripts.srn_r84 import verify_paths,score,main,make,shifted,compare


def independent(scores):
    """Independent FP64 multiplier bisection, outside the training graph."""
    a = np.array(scores).astype(np.float64)
    a = np.exp(a-a.max(0))
    lo,hi = np.zeros_like(a[0]),np.ones_like(a[0])
    for _ in range(60):
        mid = (lo+hi)/2
        low = np.maximum(FLOOR,a*mid).sum(0)<1
        lo,hi = np.where(low,mid,lo),np.where(low,hi,mid)
    return mx.array(np.maximum(FLOOR,a*hi).astype(np.float32))


def exit_lp(r,z,y):
    return mx.stack([logprob(a,b,y) for a,b in zip(r,z)])


def stats(p,x,y):
    results = []
    for t,pi,r,z in forward(p,x,mx.full((4,x.shape[1]),4)):
        # A rotation across batch rows at equal positions, with no labels.
        rotated = mx.concatenate([pi[:,1:],pi[:,:1]],1)
        per = (r[...,None]*mx.softmax(z,-1)).sum(-2)
        tv = .5*mx.abs(per[1:]-per[:-1]).sum(-1)
        lp = exit_lp(r,z,y[t:t+16])
        joint = mx.log(pi)+lp
        q = project_scores(joint)
        losses = -mx.stack([mx.logsumexp(joint,0),
                            mx.logsumexp(lp,0)-math.log(4),
                            mx.logsumexp(mx.log(rotated)+lp,0)])
        entropy = -(q*mx.log(q)).sum(0,keepdims=True)
        block = mx.concatenate([losses,pi,pi*pi,q,(q<=FLOOR+1e-6).astype(mx.float32),entropy,tv])
        results.append(block.sum((1,2)))
    return mx.stack(results).sum(0)


def verify():
    verify_paths()
    s = mx.array(np.random.default_rng(85).normal(0,6,(4,1024)).astype("float32"))
    s = mx.concatenate([s,mx.zeros((4,1)),mx.array([[0.],[-200.],[-300.],[-400.]])],1)
    ref = independent(s)
    compare(project_scores(s),ref,2e-6,0)
    compare(mx.grad(lambda a:objective(a).sum())(s),-ref,2e-6,0)
    compare(objective(mx.zeros((4,1))),mx.array([-math.log(4)]),2e-6,0)
    assert ref.min().item()>=.049999 and ref.max().item()<=.850001
    opt = DepthAdam(make(False))
    p = dict(opt.params)
    assert sum(a.size for a in p.values())==122002
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    p["path"] = .18*mx.cos(mx.arange(64).reshape(32,2))
    x,_,y = shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(85)))
    ds = mx.array([[1,4],[3,2],[4,1],[2,3]])
    for (_,pi,r,z),(_,a,b) in zip(forward(p,x,ds),exits(p,x,ds,4)):
        compare(pi,mx.full(pi.shape,.25),1e-6,0)
        compare(r,a,1e-6,0)
        compare(z,b,2e-5,0)
    p["depth_w"] = .2*mx.cos(mx.arange(128).reshape(32,4))
    p["depth_b"] = mx.array([.6,1.,-2.,.4])
    qs = [independent(mx.log(pi)+exit_lp(r,z,y[t:t+16])) for t,pi,r,z in forward(p,x,ds)]
    def oracle(w):
        v = 0.
        for q,(t,pi,r,z) in zip(qs,forward(w,x,ds)):
            v += (q*(mx.log(q)-mx.log(pi)-exit_lp(r,z,y[t:t+16]))).sum()
        return v/y.size
    v,g = opt.grad(p,x,ds,y,4)
    ref,a = mx.value_and_grad(oracle)(p)
    compare(v,ref,2e-5,0)
    for k in g:
        compare(g[k],a[k],5e-6,2e-3)
    assert mx.abs(g["depth_w"]).max().item()>1e-7
    prob = predict(p,x)
    compare(prob.sum(-1),mx.ones(prob.shape[:-1]),3e-6,0)
    alt = mx.concatenate([x[:35],(x[35:]+79)%1015])
    compare(prob[:,:35],predict(p,alt)[:,:35],2e-6,0)
    lp = mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).sum()
    sm = stats(p,x,y)
    compare(sm[0],-lp,1e-3,1e-6)
    compare(sm[3:11],stats(p,x,(y+13)%1015)[3:11],1e-6,0)
    assert mx.abs(prob-predict(dict(p,depth_w=mx.zeros((32,4)),depth_b=mx.zeros((4,))),x)).max().item()>1e-8
    print("PASS R85 bisection, floor, envelope, all gradients, normalized causal mixture, no target routing",flush=True)


def evaluate(p,val,d,size):
    b,rows = score(p,val,d,size)
    if d==4:
        f = mx.compile(lambda x,y:stats(p,x,y))
        values = np.stack([np.array(f(x,y)) for x,_,y in map(shifted,val.split(32))]).sum(0,dtype=np.float64)
        assert np.isfinite(values).all()
        a = values/val.numel()
        assert abs(a[3:7].sum()-1)<2e-5 and a[11:15].min()>.04999
        print("D4 cache BPB mixture/uniform/rotate",values[:3]/(math.log(2)*262007),
              "prior",a[3:7],"std",np.sqrt(np.maximum(0,a[7:11]-a[3:7]**2)),
              "responsibility",a[11:15],"on floor",a[15:19],
              "exp(mean entropy)",np.exp(a[19]),"adjacent TV",a[20:],flush=True)
    return b,rows


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),optimizer=DepthAdam,
         verify_model=verify,evaluate=evaluate)
