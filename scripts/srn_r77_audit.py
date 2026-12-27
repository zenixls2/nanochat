"""Frozen interventions and matched token-budget context screens."""
import math
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_repr import (COMPACT, MULTI, ReprAdam, encode, emission, predict,
                               objective, transport)
from scripts.srn_repr_train import make, prepare, digest, compare, shifted, check, score


def intervention(p,x,f,y,mode):
    if mode=="mute_read":
        p = dict(p,read=mx.zeros_like(p["read"]),read2=mx.zeros_like(p["read2"]))
    pi,A,path,g,h = encode(p,x,f,16,COMPACT)
    u = emission(p,g,h,COMPACT,y)
    if mode!="identity_inner":
        u = transport(path,u,16,"cap")
    r = mx.broadcast_to(pi,(x.shape[1],80))
    terms = []
    for v in u:
        post = r*mx.tile(v,(1,5))
        z = post.sum(-1,keepdims=True)
        terms.append(-mx.log(z[:,0]))
        if mode=="unobserved":
            r = r@A
            r = r/r.sum(-1,keepdims=True)
        else:
            r = post/z
            if mode!="identity_outer":
                r = r@A
    return mx.stack(terms)


def audit(p,val):
    modes = ("normal","unobserved","identity_outer","identity_inner","mute_read")
    for mode in modes:
        y = val[:2]
        a = intervention(p,*shifted(y),mode)
        b = intervention(p,*shifted((y+1)%1015),mode)
        assert mx.abs(a-b).max().item()>1e-4
        suffix = y.clone()
        suffix[:,30:] = (suffix[:,30:]+1)%1015
        compare(intervention(p,*shifted(suffix),mode)[:30],a[:30],2e-6,1e-5)
        if mode=="normal":
            compare(a.mean(),objective(p,*shifted(y),16,COMPACT),2e-6,1e-5)
    print("PASS frozen interventions, prefix isolation and objective",flush=True)
    for mode in modes:
        fn = mx.compile(lambda x,f,y: intervention(p,x,f,y,mode))
        nats = np.concatenate([np.array(fn(*shifted(y))).sum(0,dtype=np.float64)
                               for y in val.split(32)])
        if mode=="normal":
            ref = nats
            assert abs(ref.sum()/math.log(2)/262007-2.26602569)<3e-6
        delta = (nats-ref)/math.log(2)/64
        print(mode,"BPB",nats.sum()/math.log(2)/262007,"delta_bits/token",
              delta.mean(),"row_se",delta.std(ddof=1)/math.sqrt(len(delta)),flush=True)


def context_preflight(width):
    m = make(False)
    opt = ReprAdam(m,MULTI,True)
    opt.params["out"] = mx.eye(32)*.02
    y = torch.randint(1015,(2048//width,width),generator=torch.Generator().manual_seed(77))
    x,f,t = shifted(y)
    compare(x[1:],t[:-1],0,0)
    assert (x[0]==1015).all().item()
    a,g = opt.grad(opt.params,x,f,t,16)
    assert all(mx.isfinite(v).all().item() for v in g.values())
    compare(a,objective(opt.params,x,f,t,16,MULTI),2e-5,0)
    # Test the last position and a truncated prefix on one stream.
    x,t = x[:,:1],t[:,:1]
    pi,A,path,G,H = encode(opt.params,x,f,16,MULTI)
    u = transport(path,emission(opt.params,G,H,MULTI,t),16,"cap")
    from nanochat.srn_r75_filter import filtered
    post = filtered(pi,A,u)
    for n in (width//2,width):
        _,_,_,g,_ = encode(opt.params,x[:n],f,16,MULTI,reference=True)
        compare(G[n-1],g[-1],2e-5,1e-4)
        r = post[n-2]@A
        z = (r*mx.tile(u[n-1],(1,5))).sum()
        # Avoid a T x 16 x vocab materialization for the full batch.
        b = predict(opt.params,x[:n],f,16,MULTI)[-1,0]
        compare(b.sum(),mx.array(1.),2e-5,0)
        compare(mx.log(z),mx.log(b[t[n-1,0]]),2e-5,0)
    print("PASS width",width,"shift, gradient, prefix, filter and likelihood",flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    assert mx.metal.is_available() and mx.default_device().type==mx.gpu
    path = data/"r76full/cmfulrw-final.npz"
    assert digest(path)=="5cd3cedba017f1721ce0087d52fd3eacc2b5fd841b54ac99120ba46672202e62"
    check(COMPACT,True)
    check(MULTI,True)
    widths = (128,256,512)
    for width in widths:
        context_preflight(width)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    audit(mx.load(str(path)),val)
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    for width in (64,*widths):
        m = make(False)
        opt = ReprAdam(m,MULTI,True)
        assert abs(score(opt.params,MULTI,m,val)-3.983458)<3e-6
        start = time.monotonic()
        with cache.open("rb") as f:
            for i,d in enumerate(ds[:1024],1):
                batch = torch.from_numpy(np.fromfile(f,"<u2",2048).astype("int64"))
                opt.step(shifted(batch.reshape(-1,width)),d,i)
                if i==64:
                    warm = time.monotonic()
        end = time.monotonic()
        path = out/f"width{width}.npz"
        mx.savez(str(path),**opt.params)
        bpb = score(opt.params,MULTI,m,val)
        if width==64:
            assert abs(bpb-2.61674798)<1e-5
        assert abs(score(mx.load(str(path)),MULTI,m,val)-bpb)<1e-6
        # Same held-out positions at each length, compare native 64 and 512 resets.
        long = val.flatten()[:512*200].reshape(200,512)
        def bits(n):
            return np.mean([objective(opt.params,*shifted(y),16,MULTI,True).item()
                            for y in long.reshape(-1,n).split(2048//n)])/math.log(2)
        print("width",width,"BPB64",bpb,"bits64",bits(64),"bits512",bits(512),
              "seconds",end-start,"warm tok/s",960*2048/(end-warm),digest(path),flush=True)
        del opt
        mx.clear_cache()
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
