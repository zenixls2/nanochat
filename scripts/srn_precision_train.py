"""R61-K: fresh ClimbMix training, using exactly the R59 stream."""
import json
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_precision import Precision
from scripts.srn_precision_checks import check
from scripts.srn_climb import prepare,digest


def evaluate(net,val):
    nll = 0.
    for start in range(0,len(val),16):
        y = val[start:start+16]
        x = np.roll(y,1,axis=1)
        x[:,0] = net.bos
        assert np.array_equal(x[:,1:],y[:,:-1])
        p = np.asarray(net.predict(x))
        assert np.isfinite(p).all() and p.min()>0
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-4)
        nll -= np.log2(np.take_along_axis(p,y[...,None],-1).astype(float)).sum()
    return nll/262007


def main(data,out):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    check()
    net = Precision()
    fields = ("pi","a","b","g")
    assert sum(getattr(net,k).size for k in fields)==123424
    rng = np.random.default_rng(610)
    y = rng.integers(1015,size=(3,64),dtype=np.int32)
    x = np.roll(y,1,axis=1)
    x[:,0] = net.bos
    p = np.array(net.predict(x))
    x[:,32:] = 5
    np.testing.assert_allclose(np.array(net.predict(x))[:,:32],p[:,:32],atol=1e-6)
    ll = np.log(np.take_along_axis(p,y[...,None],-1).astype(float)).sum()
    np.testing.assert_allclose(ll,net.expected(y)[-1].item(),atol=.001)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert bos==net.bos and val.numel()==103680 and int(lens[val].sum())==262007
    val = val.numpy().astype(np.int32)
    steps = cache.stat().st_size//4096
    assert steps==48397
    elapsed = 0.
    with cache.open("rb") as train:
        for i in range(steps+1):
            if i in (0,256,1024,steps) or i%4096==0:
                score = evaluate(net,val)
                line = dict(step=i,tokens=i*2048,bpb=score,seconds=elapsed,
                            depth=net.depth,peak_mib=mx.get_peak_memory()/2**20)
                print(line,flush=True)
                with (out/"curve.jsonl").open("a") as f:
                    print(json.dumps(line),file=f)
                if i:
                    tmp = out/"writing.npz"
                    np.savez(tmp,step=i,rho=net.rho,tol=net.tol,
                             **{k:np.array(getattr(net,k)) for k in fields})
                    tmp.replace(out/"latest.npz")
            if i==steps:
                break
            y = np.fromfile(train,dtype="<u2",count=2048).astype(np.int32).reshape(32,64)
            assert y.max()<bos
            start = time.perf_counter()
            stats = net.expected(y)
            net.maximize(stats,eta=.1*(1+i/128)**(-.55))
            elapsed += time.perf_counter()-start
    copy = Precision()
    with np.load(out/"latest.npz",allow_pickle=False) as f:
        assert int(f["step"])==steps and f["rho"]==copy.rho and f["tol"]==copy.tol
        for k in fields:
            np.testing.assert_array_equal(np.asarray(getattr(net,k)),f[k])
            setattr(copy,k,mx.array(f[k]))
    np.testing.assert_allclose(evaluate(copy,val),score,atol=1e-6)
    print("PASS R61 final parameters and held-out replay",flush=True)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
