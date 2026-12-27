"""Guarded R78 screen / full replay. No label inputs in predict()."""
import gc
import math
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_hybrid import ARMS, HybridAdam, predict, nll, prior
from nanochat.srn_repr import predict as baseline, VECTOR
from scripts.srn_repr_train import shifted, make, prepare, digest, compare


def checks(arm):
    m = make(False)
    opt = HybridAdam(m,arm)
    p = dict(opt.params)
    batch = torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(78))
    x,f,y = shifted(batch)
    ref = HybridAdam(m,"vector").params
    compare(predict(p,x),baseline(ref,x,f,16,VECTOR+"W"),1e-6,1e-5)
    for k,j in (("out",3),("other",5)):
        if k in p:
            p[k] = .12*mx.sin(mx.arange(1024).reshape(32,32)*j)
    changed = batch.clone()
    changed[:,31:] = (changed[:,31:]+7)%1015
    xx,_,_ = shifted(changed)
    for d in (0,1,16):
        prob = predict(p,x,d)
        compare(prob.sum(-1),mx.ones(x.shape),2e-6,1e-5)
        compare(prob[:32],predict(p,xx,d)[:32],2e-6,1e-5)
        def oracle(w):
            z = predict(w,x,d)
            return -mx.log(mx.take_along_axis(z,y[...,None],axis=-1)).mean()
        v,g = opt.grad(p,x,f,y,d)
        compare(v,oracle(p),2e-5,0)
        if d==16:
            grads = mx.grad(oracle)(p)
            mx.eval(grads,g)
            for k in p:
                compare(grads[k],g[k],2e-6,2e-3)
                assert mx.abs(g[k]).max().item()>0,k
    if "route" in p:
        A = mx.softmax(mx.sin(mx.arange(64*4).reshape(64,1,2,2)),-1)
        u = mx.sigmoid(mx.arange(128).reshape(64,1,2)%7-2.)
        q = prior(A,u)
        compare(q.sum(-1),mx.ones((64,1)),2e-6,0)
        compare(q[:32],prior(A,mx.concatenate([u[:31],1-u[31:]]))[:32],2e-6,0)
    print("PASS",arm,"XW initial, normalized, causal scan and full-vocabulary VJP",flush=True)


def score(p,val):
    @mx.compile
    def loss(x,t):
        return nll(p,x,None,t,16)
    total = 0.
    for y in val.split(32):
        x,_,t = shifted(y)
        total += loss(x,t).item()*y.numel()
    return total/(262007*math.log(2))


def run(out,cache,val,arm,n):
    opt = HybridAdam(make(False),arm)
    count = sum(v.size for v in opt.params.values())
    assert count<=123000
    initial = score(opt.params,val)
    assert abs(initial-3.9571462)<3e-6,initial
    print("start",arm,count,initial,flush=True)
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    elapsed,best = 0.,math.inf
    with cache.open("rb") as f:
        for i,d in enumerate(ds[:n],1):
            y = torch.from_numpy(np.fromfile(f,"<u2",2048).astype("int64")).view(32,64)
            assert y.max()<1015
            start = time.monotonic()
            opt.step(shifted(y),d,i)
            elapsed += time.monotonic()-start
            if i==64:
                warm = elapsed
            if i in (320,1024,n) or i%8192==0:
                bpb = score(opt.params,val)
                assert math.isfinite(bpb)
                print(arm,i,"BPB",bpb,"seconds",elapsed,"warm",2048*(i-64)/(elapsed-warm),flush=True)
                if arm=="vector" and i==1024:
                    assert abs(bpb-2.59741086)<2e-5
                if bpb<best:
                    best = bpb
                    mx.savez(str(out/f"{arm}-best.npz"),**opt.params)
    mx.savez(str(out/f"{arm}-final.npz"),**opt.params)
    for tag,target in (("final",bpb),("best",best)):
        path = out/f"{arm}-{tag}.npz"
        p = mx.load(str(path))
        assert p.keys()==opt.params.keys() and abs(score(p,val)-target)<1e-6
        x,f,y = shifted(val[:2])
        dist = predict(p,x)
        compare(-mx.log(mx.take_along_axis(dist,y[...,None],axis=-1)).mean(),
                nll(p,x,f,y,16),3e-5,0)
        print("PASS replay",arm,tag,digest(path),flush=True)


def main(data,out):
    mx.set_cache_limit(64<<20)
    torch.set_num_threads(4)
    assert mx.metal.is_available() and mx.default_device().type==mx.gpu
    screen = out.name=="r78screen"
    arms = ARMS if screen else (out.name.removeprefix("r78"),)
    for arm in arms:
        checks(arm)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    for arm in arms:
        run(out,cache,val,arm,1024 if screen else 48397)
        gc.collect()
        mx.clear_cache()
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
