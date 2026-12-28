"""R96, matched data and causal scoring. No labels enter heads."""
import math
from pathlib import Path
import sys
import time
import torch
import numpy as np
import mlx.core as mx
from nanochat.srn_parallel import heads,loss
from scripts.srn_r93_control import train,control,shifted,compare,blocks,schedule,digest


def model(arm,depth=4):
    net = control()
    for tree in (net.params,net.m,net.v):
        for k in list(tree):
            if k in ("turn","blend","persistent") or (arm=="lt" and k not in
                "E memory memory2 read read2 glu glu2 down down2 out other gate route".split()):
                del tree[k]
        if arm=="lt":
            tree["bias"] = mx.zeros((23,))
            for s,width in (("",331),("2",328)):
                tree["gain"+s] = mx.ones((32,)) if tree is net.params else mx.zeros((32,))
                random = np.random.default_rng(96+len(s))
                tree["memory"+s] = (mx.array(random.normal(0,32**-.5,(32,96)).astype("float32"))
                                    if tree is net.params else mx.zeros((32,96)))
                a,b = mx.split(tree["glu"+s],2,-1)
                tree["glu"+s] = mx.concatenate([a[:,:width],b[:,:width]],-1)
                tree["down"+s] = tree["down"+s][:width]
        if arm=="thin":
            a,b = mx.split(tree["glu2"],2,-1)
            tree["glu2"] = mx.concatenate([a[:,:160],b[:,:160]],-1)
            tree["down2"] = tree["down2"][:160]
    if arm=="lt":
        assert sum(v.size for v in net.params.values())==122775
    net.grad = mx.value_and_grad(lambda p,x,ds,y,d:loss(p,x,y,arm=="lt",depth))
    return net


def probabilities(p,x,arm,d):
    mass,z = heads(p,x,arm=="lt",d)
    return (mass[...,None]*mx.softmax(z,-1)).sum(-2)


def check(arm,d=4):
    net = model(arm,d)
    p = dict(net.params)
    mx.random.seed(96)
    for k in ("out","other","radius_out","radius_qk"):
        if k in p:
            p[k] = .04*mx.random.normal(p[k].shape)
    x,ds,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(96)))
    def score(w):
        pr = probabilities(w,x,arm,d)
        return -mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean()
    pr = probabilities(p,x,arm,d)
    compare(pr.sum(-1),mx.ones((3,64)),3e-6,0)
    for cut in (1,17,37,56):
        alt = mx.concatenate([x[:cut],(x[cut:]+47)%1015])
        compare(pr[:,:cut],probabilities(p,alt,arm,d)[:,:cut],3e-6,0)
    assert mx.max(mx.abs(pr-probabilities(net.params,x,arm,d))).item()>1e-5
    v,g = net.grad(p,x,ds,y,4)
    w,b = mx.value_and_grad(score)(p)
    compare(v,w,2e-5,0)
    for k in g:
        compare(g[k],b[k],6e-6,3e-3)
    print("PASS R96 causal, intervention, normalization, gradients",arm,d,sum(t.size for t in p.values()),flush=True)


def profile(data):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    cache = data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    for arm,d in [("prefix",i) for i in range(1,5)]+[("thin",4),("lt",4)]:
        check(arm,d)
        net = model(arm,d)
        step = net.build(4)
        rng = torch.Generator().manual_seed(83)
        for first,n in [(0,64),(64,256)]:
            start = time.monotonic()
            for i,(x,ds,y) in enumerate(blocks(cache,first,first+n,rng),first+1):
                l,net.params,net.m,net.v = step(net.params,net.m,net.v,x,ds,y,
                    mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
                mx.async_eval(l,net.params,net.m,net.v)
            mx.eval(l,net.params,net.m,net.v)
            elapsed = time.monotonic()-start
            assert math.isfinite(l.item())
            print(arm,d,n,"ms",elapsed*1000/n,"tok/s",round(n*2048/elapsed),flush=True)
        mx.clear_cache()


def run(data,out):
    if out.name=="r96profile":
        return profile(data)
    arm = out.name[3:]
    assert arm in ("prefix","lt","thin")
    def evaluate(p,val,d,size):
        def score(x,y):
            prob = probabilities(p,x,arm,4)
            return -mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).sum()
        f = mx.compile(score)
        return sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/(math.log(2)*262007),None
    train(data,out,lambda:model(arm),lambda:check(arm),48000,evaluate)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
