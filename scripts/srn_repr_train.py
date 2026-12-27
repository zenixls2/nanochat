"""R75 matched ClimbMix screen and full training. Validation never updates weights."""
import gc
import json
import math
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_backprop import packed_inputs, adam_update, schedule, loss
from nanochat.srn_repr import ReprAdam, encode, objective, predict, SELECTED, COMPACT, next_token
from scripts.srn_backprop_train import make, prepare, digest, compare
from scripts.srn_refresh import rank
from nanochat.srn_repr import VECTOR, COUPLED, MULTI


ARMS = ("base","small","e","eq","eqf","eqfm","eqfma","em","efm","eqfmaj")
SCREEN76 = ("em","cm","cmf","cmfu","cmful","cmfulw")


def check(arm,fused):
    m = make(False)
    opt = ReprAdam(m,arm,fused)
    p = dict(opt.params)
    rng = torch.Generator().manual_seed(75)
    y = torch.randint(1015,(2,24),generator=rng)
    x,f,t = packed_inputs(m,y)
    ref = ReprAdam(m,"base").params
    if "X" not in arm:
        compare(objective(p,x,f,t,16,arm),loss(ref,x,f,t,16,fast=True,mode="cap"),2e-5,0)
    else:
        assert not set(p).intersection(("pi","t","s","site","b","query","key","value"))
    for k in ("out","qkv","gate","accept"):
        if k in p:
            p[k] = p[k]+.12*mx.sin(mx.arange(p[k].size).reshape(p[k].shape))
    altered = y.clone()
    altered[:,17:] = 19
    xx,ff,_ = packed_inputs(m,altered)
    for d in (0,2,16):
        probs = predict(p,x,f,d,arm)
        compare(probs.sum(-1),mx.ones(x.shape),2e-5,0)
        compare(predict(p,xx,ff,d,arm)[:18],probs[:18],2e-6,1e-5)
        oracle = -mx.log(mx.take_along_axis(probs,t[...,None],axis=-1)).mean()
        if d==16 and arm in (SELECTED,COMPACT):
            for length in (0,8,20):
                compare(next_token(p,y[0,:length].tolist(),arm),probs[length,0],1e-6,1e-5)
        nll,g = opt.grad(p,x,f,t,d)
        compare(oracle,nll,2e-5,0)
        if d==16:
            def reference(w):
                a = predict(w,x,f,d,arm)
                return -mx.log(mx.take_along_axis(a,t[...,None],axis=-1)).mean()
            h = mx.grad(reference)(p)
            mx.eval(h,g)
            for k in g:
                compare(g[k],h[k],1e-6,2e-3)
                assert mx.abs(g[k]).max().item()>0,k
    if "j" in arm:
        batch = packed_inputs(m,torch.randint(1015,(32,5),generator=rng))
        a,b = ReprAdam(m,arm,fused),ReprAdam(m,arm,fused)
        assert abs(microstep(a,batch,7,1)-b.step(batch,7,1))<2e-5
        for k in a.m:
            compare(a.m[k],b.m[k],1e-7,2e-3)
    print("PASS",arm,"causal, mass, step zero, full-vocab likelihood and gradients",flush=True)


def shifted(y):
    ids = np.ascontiguousarray(y.numpy().T,dtype=np.int32)
    x = np.empty_like(ids)
    x[0],x[1:] = 1015,ids[:-1]
    return mx.array(x),mx.zeros((1,)),mx.array(ids)


def context_test(p,arm,val):
    # Predict the last 32 tokens with a 64-token distant prefix swapped
    # between examples. The intervening 32 inputs and all targets are fixed.
    seq = val.reshape(-1,128)
    def bits(y):
        def block(stop):
            return objective(p,*shifted(y[:,:stop]),16,arm)*stop/math.log(2)
        return (block(128)-block(96))/32
    rows = []
    for y in seq.split(10):
        changed = y.clone()
        changed[:,:64] = y[:,:64].roll(1,0)
        rows.append((bits(changed)-bits(y)).item())
    print("remote_delta_bits_per_token",arm,float(np.mean(rows)),
          "batch_se",float(np.std(rows,ddof=1)/math.sqrt(len(rows))),flush=True)


def score(p,arm,m,val):
    total = 0.
    for y in val.split(4 if "j" in arm else 32):
        batch = packed_inputs(m,y)
        total += objective(p,*batch,16,arm).item()*y.numel()
    return total/(262007*math.log(2))


def microstep(opt,batch,d,i):
    # Bound the 16 x 1024 joint softmax tape; one Adam update per 2048 labels.
    if d not in opt.graphs:
        opt.graphs[d] = mx.compile(lambda p,x,f,t: opt.grad(p,x,f,t,d))
    g = {k:mx.zeros_like(v) for k,v in opt.params.items()}
    nll = mx.array(0.)
    for a in range(0,32,4):
        v,part = opt.graphs[d](opt.params,*(z[:,a:a+4] for z in batch))
        nll = nll+v/8
        g = {k:g[k]+part[k]/8 for k in g}
        mx.eval(nll,g)
    opt.params,opt.m,opt.v = adam_update(opt.params,opt.m,opt.v,g,schedule(i),1-.9**i,1-.999**i)
    return opt.finish(nll,i)


def train(cache,val,out,arm,n,fused):
    m = make(False)
    opt = ReprAdam(m,arm,fused)
    count = sum(v.size for v in opt.params.values())
    assert count<=123000
    initial = score(opt.params,arm,m,val)
    if "X" not in arm:
        assert abs(initial-3.983458)<3e-6,initial
    print("start",arm,count,initial,flush=True)
    mx.reset_peak_memory()
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    elapsed = warm = 0.
    best = float("inf")
    with cache.open("rb") as reader:
        for i,d in enumerate(ds[:n],1):
            y = torch.from_numpy(np.fromfile(reader,dtype="<u2",count=2048).astype("int64")).view(32,64)
            assert y.max()<1015
            t = time.monotonic()
            batch = shifted(y) if arm.startswith("c") else packed_inputs(m,y)
            if "j" in arm:
                microstep(opt,batch,d,i)
            else:
                opt.step(batch,d,i)
            elapsed += time.monotonic()-t
            if i==64:
                warm = elapsed
            if i in (320,1024,n) or i%8192==0:
                bpb = score(opt.params,arm,m,val)
                assert math.isfinite(bpb)
                vec = encode(opt.params,*packed_inputs(m,val[:32])[:2],16,arm)[-1]
                er = rank(torch.tensor(np.array(vec))) if vec is not None else None
                if arm==SELECTED or arm.startswith("c"):
                    h = encode(opt.params,*packed_inputs(m,val[:32])[:2],16,arm,hidden=True)[-1]
                    print("hidden rank",i,rank(torch.tensor(np.array(h))),flush=True)
                stats = dict(arm=arm,step=i,bpb=bpb,params=count,projected_rank=er,
                             seconds=elapsed,tok_s=(i-64)*2048/(elapsed-warm),peak=mx.get_peak_memory())
                print(stats,flush=True)
                with (out/"curve.jsonl").open("a") as stream:
                    print(json.dumps(stats),file=stream)
                if bpb<best:
                    best = bpb
                    mx.savez(str(out/f"{arm}-best.npz"),**opt.params)
    path = out/f"{arm}-final.npz"
    mx.savez(str(path),**opt.params)
    for suffix,target in (("final",bpb),("best",best)):
        path = out/f"{arm}-{suffix}.npz"
        saved = mx.load(str(path))
        assert saved.keys()==opt.params.keys()
        assert abs(score(saved,arm,m,val)-target)<1e-6
        if arm in (SELECTED,COMPACT):
            x,f,_ = packed_inputs(m,val[:1])
            compare(next_token(saved,val[0,:63].tolist(),arm),predict(saved,x,f,16,arm)[-1,0],1e-6,1e-5)
        print("PASS replay",arm,suffix,digest(path),flush=True)
    if out.name.startswith(("r76","r77")):
        context_test(opt.params,arm,val)
    if out.name=="r76full":
        from scripts.srn_r76_rank import _metrics
        x,f,_ = shifted(val[:32])
        for raw in (True,False):
            z = encode(opt.params,x,f,16,arm,hidden=raw)[-1]
            print("R76", "hidden" if raw else "projected",
                  _metrics(torch.tensor(np.array(z)).transpose(0,1),torch.tensor(np.array(x)).T.long()),flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    arms,n,fused = ARMS,1024,True
    runs = {"r77screen":(VECTOR,VECTOR+"W",COMPACT+"N",COUPLED,MULTI),
            "r77vector":(VECTOR,), "r77coupled":(COUPLED,), "r77multi":(MULTI,),
            "r77wide":(VECTOR+"W",),"r77none":(COMPACT+"N",)}
    assert out.name in ("r75screen","r75check","r75full","r76screen","r76audit","r76full") or out.name in runs
    if out.name in runs:
        arms = runs[out.name]
        n = 1024 if out.name=="r77screen" else 48397
    if out.name=="r76full":
        arms,n = (COMPACT,),48397
    if out.name=="r76audit":
        arms = ("cmr","cmrw","cmfr","cmfur","cmfurw","cmfulrw")
    if out.name=="r76screen":
        arms = SCREEN76
    if out.name=="r75full":
        arms,n = (SELECTED,),48397
    assert mx.metal.is_available() and mx.default_device().type==mx.gpu
    m = make(False)
    data32 = packed_inputs(m,torch.randint(1015,(32,64),generator=torch.Generator().manual_seed(75)))
    reduced = shifted(torch.from_numpy(np.array(data32[2]).T.copy()))
    for j in (0,2):
        compare(data32[j],reduced[j],0,0)
    a,b = ReprAdam(m,"eqfma",False),ReprAdam(m,"eqfma",True)
    for i,d in enumerate((0,7,16,7),1):
        assert abs(a.step(data32,d,i)-b.step(data32,d,i))<2e-5
        for k in a.m:
            compare(a.m[k],b.m[k],2e-7,1e-3)
    print("PASS compiled Metal VJP production shape",flush=True)
    for arm in arms:
        check(arm,fused)
        if arm.startswith("c") or (out.name.startswith("r76") and arm==SELECTED):
            test = ReprAdam(m,arm).params
            test["out"] = mx.eye(32)
            long = torch.randint(1015,(2,128),generator=torch.Generator().manual_seed(76))
            x,f,y = shifted(long)
            u = predict(test,x,f,16,arm)
            if arm==COMPACT:
                compare(next_token(test,long[0,:127].tolist(),arm),u[-1,0],2e-6,1e-5)
            compare(u[:97],predict(test,x[:97],f,16,arm),3e-6,1e-5)
            compare(-mx.log(mx.take_along_axis(u,y[...,None],axis=-1)).mean(),
                    objective(test,x,f,y,16,arm),3e-5,0)
    if out.name=="r75check":
        return
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    if out.name=="r76audit":
        from scripts.srn_r76_rank import audit
        audit(data,val)
        context_test(mx.load(str(data/"r75full/em-final.npz")),SELECTED,val)
    if out.name=="r75screen":
        reference = out/"unfused"
        reference.mkdir()
        train(cache,val,reference,"base",320,False)
    (out/"config.json").write_text(json.dumps(dict(arms=arms,steps=n,seed=75,
        depth_seed=58,optimizer="adam",filter="metal",refresh=2,validation_depth=16)))
    for arm in arms:
        train(cache,val,out,arm,n,fused)
        gc.collect()
        mx.clear_cache()
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
