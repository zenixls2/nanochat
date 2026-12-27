"""R81 matched fixed-depth screen. Run with the weights-only guard."""
import math
from pathlib import Path
import sys
import time
import mlx.core as mx
import torch
from nanochat.srn_inside import predict as original
from nanochat.srn_lastkv import LoopAdam, chunk, loss, predict
from scripts.srn_r80 import batches, shifted, prepare, digest, compare, make

ARMS = {"once":(1,None),"tied":(3,None),"last":(3,16)}


def verify():
    x,_,y = shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(81)))
    assert (x[0]==1015).all().item() and (x[1:]==y[:-1]).all().item()
    p = dict(LoopAdam(make(False),3,16).params)
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    compare(predict(p,x,1,None),original(p,x),2e-6,0)
    for rounds,size in ARMS.values():
        def oracle(w):
            return -mx.log(mx.take_along_axis(predict(w,x,rounds,size),y[...,None],-1)).mean()
        l,g = mx.value_and_grad(loss)(p,x,y,rounds,size)
        o,r = mx.value_and_grad(oracle)(p)
        compare(l,o,2e-5,0)
        for key in p:
            compare(g[key],r[key],4e-6,2e-3)
            if size:
                assert mx.abs(g[key]).max().item()>0,key
        prob = predict(p,x,rounds,size)
        compare(prob.sum(-1),mx.ones(x.shape),2e-6,0)
        altered = mx.concatenate([x[:35],(x[35:]+71)%1015])
        compare(prob[:35],predict(p,altered,rounds,size)[:35],2e-6,0)
    for t in (15,16,17,31,32,33,47,48,49):
        compare(prob[t-1],predict(p,x[:t])[-1],2e-6,0)
    control = predict(p,x,3,None)
    compare(prob[:16],control[:16],2e-6,0)
    assert mx.abs(prob[16:]-control[16:]).max().item()>1e-6
    assert mx.abs(prob-predict(p,x,1,16)).max().item()>1e-6
    zero = {k:mx.zeros_like(v) for k,v in p.items()}
    compare(predict(zero,x),mx.full(prob.shape,1/1024),1e-7,0)
    _,_,state = chunk(p,x[:16],3)
    # Isolate the path from the next chunk's hidden state to the old final KV.
    def later(kv):
        h,_,_ = chunk(p,x[16:32],3,(None,state[1][:-1]+[kv],state[2]))
        return h.sum()
    assert mx.abs(mx.grad(later)(state[1][-1])).max().item()>0
    for t in (16,32,48):
        _,_,state = chunk(p,x[t:t+16],3,state)
    assert state[0].shape==(2,48,40) and len(state[1])==4
    print("PASS R80 single, gradients, cross-chunk credit, prefix replay, depth, cache, zero",flush=True)


def score(p,val,rounds,size):
    @mx.compile
    def bits(x,y):
        dist = predict(p,x,rounds,size)
        return -mx.log2(mx.take_along_axis(dist,y[...,None],-1)).sum((1,2))
    target = mx.zeros((64,))
    for batch in val.split(32):
        x,_,y = shifted(batch)
        target = target+bits(x,y)
        mx.eval(target)
    return target.sum().item()/262007,(target.reshape(4,16).sum(-1)/25920).tolist()


def run(out,cache,val,arm):
    rounds,size = ARMS[arm]
    opt = LoopAdam(make(False),rounds,size)
    count = sum(v.size for v in opt.params.values())
    initial = score(opt.params,val,rounds,size)[0]
    assert count<=123000 and abs(initial-3.9571462)<3e-6
    print("start",arm,count,initial,flush=True)
    start = time.monotonic()
    for i,batch in enumerate(batches(cache,1024),1):
        opt.step(shifted(batch),2,i)
        if i==64:
            warm = time.monotonic()
    end = time.monotonic()
    bpb,parts = score(opt.params,val,rounds,size)
    assert math.isfinite(bpb)
    path = out/f"{arm}.npz"
    mx.savez(str(path),**opt.params)
    p = mx.load(str(path))
    assert p.keys()==opt.params.keys() and abs(score(p,val,rounds,size)[0]-bpb)<1e-6
    print(arm,"BPB",bpb,"bits/token by chunk",parts,"seconds",end-start,
          "warm",960*2048/(end-warm),"PASS replay",digest(path),flush=True)
    if size:
        for n,s in ((1,16),(2,16),(4,16),(3,None)):
            print("frozen last",n,s,score(p,val,n,s),flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    assert mx.default_device().type==mx.gpu
    verify()
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    for arm in ARMS:
        run(out,cache,val,arm)
        mx.clear_cache()
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
