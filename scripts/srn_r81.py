"""R81 matched fixed-depth screen. Run with the weights-only guard."""
import math
from pathlib import Path
import sys
import time
import mlx.core as mx
import torch
from nanochat.srn_inside import predict as original
from nanochat.srn_lastkv import LoopAdam, chunk, loss, predict, head
from nanochat.srn_repr import rms
from scripts.srn_r80 import batches, shifted, prepare, digest, compare, make

ARMS = {"once":(1,None),"tied":(3,None),"last":(3,16)}


def log_target(p,x,y,rounds,size):
    r,z = head(p,x,rounds,size)
    local = mx.take_along_axis(z,y[...,None,None],axis=-1)[...,0]-mx.logsumexp(z,-1)
    return mx.logsumexp(mx.log(r)+local,-1)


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
        compare(log_target(p,x,y,rounds,size),
                mx.log(mx.take_along_axis(prob,y[...,None],-1)[...,0]),5e-6,0)
        extreme = dict(p,gate=mx.where(mx.arange(1024)==0,-200.,p["gate"]))
        ids = mx.zeros_like(y)
        rare = log_target(extreme,x,ids,rounds,size)
        assert mx.isfinite(rare).all().item() and rare.max().item() < -150
        compare(-rare.mean(),loss(extreme,x,ids,rounds,size),1e-4,0)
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
    final,_,state = chunk(p,x[:16],3)
    # On chunk zero, stopping one round early exposes the last attention input.
    before,_,_ = chunk(p,x[:16],2)
    projected = (rms(before)@p["memory2"])[...,8:]
    compare(state[1][-1],projected,2e-6,0)
    assert mx.abs(projected-(rms(final)@p["memory2"])[...,8:]).max().item()>1e-5
    # Isolate the path from the next chunk's hidden state to the old final KV.
    def later(kv):
        h,_,_ = chunk(p,x[16:32],3,(None,state[1][:-1]+[kv],state[2]))
        return h.sum()
    assert mx.abs(mx.grad(later)(state[1][-1])).max().item()>0
    for t in (16,32,48):
        previous = state[1][-1]
        _,_,state = chunk(p,x[t:t+16],3,state)
        compare(state[0][:,-16:],previous,0,0)
        compare(state[0][:,:16],projected,2e-6,0)
    print("PASS final attention input KV, previous-only promotion and immutable old history",flush=True)
    assert state[0].shape==(2,48,40) and len(state[1])==4
    print("PASS R80 single, gradients, cross-chunk credit, prefix replay, depth, cache, zero",flush=True)


def score(p,val,rounds,size):
    @mx.compile
    def bits(x,y):
        return -log_target(p,x,y,rounds,size).sum(1)/math.log(2)
    target = mx.zeros((64,))
    for batch in val.split(32):
        x,_,y = shifted(batch)
        target = target+bits(x,y)
        mx.eval(target)
    assert mx.isfinite(target).all().item()
    return target.sum().item()/262007,(target.reshape(4,16).sum(-1)/25920).tolist()


def run(out,cache,val,arm,steps):
    rounds,size = ARMS[arm]
    opt = LoopAdam(make(False),rounds,size)
    count = sum(v.size for v in opt.params.values())
    initial = score(opt.params,val,rounds,size)[0]
    assert count<=123000 and abs(initial-3.9571462)<3e-6
    print("start",arm,count,initial,flush=True)
    start = time.monotonic()
    excluded = 0.
    best = math.inf
    for i,batch in enumerate(batches(cache,steps),1):
        opt.step(shifted(batch),2,i)
        if i==64:
            warm = time.monotonic()
        if steps>1024 and (i==1024 or i%8192==0 or i==steps):
            mark = time.monotonic()
            metric = score(opt.params,val,rounds,size)[0]
            assert math.isfinite(metric)
            if metric<best:
                best = metric
                mx.savez(str(out/"best.npz"),**opt.params)
            print("step",i,"BPB",metric,"seconds",mark-start-excluded,
                  "blend",mx.sigmoid(opt.params["blend"]).tolist(),flush=True)
            excluded += time.monotonic()-mark
    end = time.monotonic()
    bpb,parts = score(opt.params,val,rounds,size)
    assert math.isfinite(bpb)
    path = out/f"{arm}.npz"
    mx.savez(str(path),**opt.params)
    p = mx.load(str(path))
    assert p.keys()==opt.params.keys() and abs(score(p,val,rounds,size)[0]-bpb)<1e-6
    print(arm,"BPB",bpb,"bits/token by chunk",parts,"seconds",end-start-excluded,
          "warm",(steps-64)*2048/(end-warm-excluded),"PASS replay",digest(path),flush=True)
    if steps>1024:
        assert abs(score(mx.load(str(out/"best.npz")),val,rounds,size)[0]-best)<1e-6
        print("PASS best",best,digest(out/"best.npz"),flush=True)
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
    if out.name=="r81audit":
        path = data/"r81full"/"last.npz"
        assert digest(path)=="ad956530cd89b014d8c5350a4db104f1ae0fd2d335bf2ccec78616ae7408c750"
        p = mx.load(str(path))
        for n,s in ((3,16),(1,16),(2,16),(4,16),(3,None)):
            bpb,parts = score(p,val,n,s)
            if (n,s)==(3,16):
                assert abs(bpb-2.11004)<2e-6
            print("log replay",n,s,bpb,parts,flush=True)
        cache.unlink()
        return
    full = out.name=="r81full"
    for arm in (("last",) if full else ARMS):
        run(out,cache,val,arm,48397 if full else 1024)
        mx.clear_cache()
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
