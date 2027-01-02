"""MLX-only R228 training worker. Reference checks run in a separate guarded job."""
import hashlib
import math
import resource
import sys
from pathlib import Path
from time import monotonic
import numpy as np
import mlx.core as mx
from nanochat.cfn_exact import optimizer,objective
from nanochat.cfn_grouped import initial,expand
from nanochat.srn_backprop import schedule
from scripts.cfn226 import setup,check


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def base(seed=107):
    # cfn131.initial + cfn212 free96, without importing the research runners.
    class Seed(str):
        init_seed=seed
    p={k:mx.array(np.array(v,copy=True)) for k,v in expand(initial(Seed("xor8")),"xor8").items()}
    extra=np.random.default_rng(212).normal(0,.1,(1024,56)).astype("f")
    p.update(extra_decoder=mx.array(extra),extra_out=mx.zeros((96,56)),extra_other=mx.zeros((96,56)))
    def decode(w):
        z=w.copy()
        for k in ("decoder","out","other"):
            z[k]=mx.concatenate([w[k],z.pop("extra_"+k)],1)
        return z
    return p,decode


def batches(cache):
    with cache.open("rb") as f:
        for _ in range(48000//16):
            ids=np.frombuffer(f.read(16*4096),"<u2").reshape(16,32,64)
            assert ids.max()<1015
            y=np.ascontiguousarray(ids.transpose(0,2,1),dtype=np.int32)
            x=np.empty_like(y)
            x[:,0],x[:,1:]=1015,y[:,:-1]
            for a,b in zip(x,y):
                yield mx.array(a),mx.array(b)


def fit(out,p,loss,stream,*,short_update=None,learning_rate=schedule,average=False):
    short=short_update is not None
    update,flat,view=(short_update if short else optimizer)(p)
    if average:
        from scripts import cfn_tail_average as tail
        tail.check_average(flat,view,p)
        count=0
    beta=.95 if short else .999
    @mx.compile
    def step(w,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(loss)(w,x,y)
        return l,*update(w,m,v,g,lr,c1,c2)
    out.mkdir()
    m=v=mx.zeros(785104)
    mx.eval(p,m,v)
    start=monotonic()
    for i,(x,y) in enumerate(stream,1):
        sample=short and (i==64 or i%1024==0 or i==48000)
        if sample:
            before=flat(p)
        l,p,m,v=step(p,m,v,x,y,mx.array(learning_rate(i)),mx.array(1-.9**i),mx.array(1-beta**i))
        mx.async_eval(l,p,m,v)
        if average and (index:=tail.sample_index(i)):
            assert index==count+1
            count=index
            mean=flat(p) if count==1 else tail.update(mean,flat(p),mx.array(count,mx.float32))
            mx.async_eval(mean)
            if i==48000:
                assert count==128
                p=view(mean)
        if sample:
            change=mx.abs(flat(p)-before).max().item()
            assert change<.00374
            print(i,"sampled max coordinate step",change,flush=True)
            del before
        if i==64 or i%1024==0 or i==48000:
            mx.eval(p,m,v)
            assert math.isfinite(l.item())
            elapsed=monotonic()-start
            mem=[resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,mx.get_active_memory(),
                 mx.get_cache_memory(),mx.get_peak_memory()]
            print(i,"nll",l.item(),"seconds",elapsed,"tok/s",round(i*2048/elapsed),
                  "MiB macOS peak RSS/live/cache/peak",[round(a/2**20,2) for a in mem],flush=True)
    assert i==48000
    path=out/"exits.npz"
    mx.savez(str(path),**p)
    back=mx.load(str(path))
    assert p.keys()==back.keys() and all(mx.array_equal(a,back[k]).item() for k,a in p.items())
    print("48000 replay",digest(path),flush=True)


def reference(cache,p,decode):
    import torch
    from scripts.srn_r93_control import blocks
    old,unpack=setup("r228")
    for a,b in ((p,old),(decode(p),unpack(old))):
        assert list(a)==list(b)
        for k in a:
            assert mx.array_equal(a[k].view(mx.uint32),b[k].view(mx.uint32)).item(),k
    original=blocks(cache,0,48000,torch.Generator().manual_seed(83))
    for i,((x,y),(a,_,b)) in enumerate(zip(batches(cache),original,strict=True),1):
        assert np.array_equal(np.asarray(x),np.asarray(a)) and np.array_equal(np.asarray(y),np.asarray(b))
    assert i==48000
    print("PASS identical raw and expanded initialization and 48000 shifted batches",flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p,decode=setup("r228",base)
    check(p,decode)
    if out.name=="r228rsscheck":
        reference(cache,p,decode)
    else:
        assert out.name=="r228rss" and "torch" not in sys.modules
        mx.clear_cache()
        fit(out,p,lambda w,x,y:objective(decode(w),x,y),batches(cache))
        assert "torch" not in sys.modules
