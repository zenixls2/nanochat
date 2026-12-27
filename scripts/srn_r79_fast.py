"""Paired short run or full fast retraining of the R78 Mix objective."""
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_mix_fast import FastAdam
from nanochat.srn_hybrid import HybridAdam, nll, predict
from scripts.srn_r78 import checks, score, make, shifted, prepare, digest, compare


def verify():
    checks("mix")
    fast = FastAdam(make(False))
    p = dict(fast.params)
    p["out"] = mx.sin(mx.arange(1024).reshape(32,32))*.13
    p["other"] = -.6*p["out"]
    batch = torch.randint(1015,(32,64),generator=torch.Generator().manual_seed(79))
    x,f,y = shifted(batch)
    for d in (0,1,16):
        v,g = fast.grad(p,x,f,y,d)
        l,r = mx.value_and_grad(nll)(p,x,f,y,d)
        compare(l,v,2e-5,0)
        for k in p:
            compare(g[k],r[k],2e-6,2e-3)
    print("PASS fused objective, both heads and all weight gradients",flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    verify()
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    full = out.name=="r80fast"
    steps = len(ds) if full else 1024
    for fast in ((True,) if full else (False,True)):
        opt = FastAdam(make(False)) if fast else HybridAdam(make(False),"mix")
        assert abs(score(opt.params,val)-3.9571462)<3e-6
        start = time.monotonic()
        with cache.open("rb") as stream:
            for i,d in enumerate(ds[:steps],1):
                batch = torch.from_numpy(np.fromfile(stream,"<u2",2048).astype("int64")).view(32,64)
                assert batch.max()<1015
                opt.step(shifted(batch),d,i)
                if i==64:
                    warm = time.monotonic()
                if full and i%8192==0:
                    print("step",i,"elapsed",time.monotonic()-start,flush=True)
        end = time.monotonic()
        bpb = score(opt.params,val)
        path = out/("fast.npz" if fast else "ref.npz")
        mx.savez(str(path),**opt.params)
        p = mx.load(str(path))
        assert abs(score(p,val)-bpb)<1e-6
        x,f,y = shifted(val[:3])
        compare(-mx.log(mx.take_along_axis(predict(p,x),y[...,None],axis=-1)).mean(),
                opt.grad(p,x,f,y,16)[0],2e-5,0)
        print("fast",fast,"BPB",bpb,"elapsed",end-start,"warm",(steps-64)*2048/(end-warm),
              "SHA",digest(path),flush=True)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
