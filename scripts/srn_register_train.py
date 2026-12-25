"""R64 checks, full first shard and frozen register interventions."""
import json
from itertools import product
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_register import Register,FIELDS,moments
from scripts.srn_climb import prepare,digest
from scripts.srn_precision_train import evaluate
from scripts.srn_multihorizon_train import evaluate_horizons


def checks():
    net = Register(4,2,2,3)
    net.g = mx.array(np.random.default_rng(64).uniform(.25,1,net.g.shape).astype("f"))
    paths = np.array(list(product(range(4),repeat=5)),np.int32)
    x = np.roll(paths,1,axis=1)
    x[:,0] = 3
    theta = [np.log(np.asarray(p,dtype=float)) for p in net.params()]
    def reference(seq):
        w = [np.exp(p) for p in theta]
        for p in w[:5]:
            p /= p.sum(-1,keepdims=True)
        pi,a,value,key,q,b,g = w
        t = np.zeros((4,4,4))
        for v,i,r,k in product(range(4),range(2),range(2),range(2)):
            s = 2*i+r
            hold,move,write,read = key[v,k]*q[i,r,k]
            t[v,s,s] += hold
            t[v,s,2*i+k] += write
            t[v,s,r::2] += move*a[i]+read*value[r]
        p = np.broadcast_to(pi,(len(seq),4))
        h = np.full(len(seq),3)
        probs = []
        for v in seq.T:
            e = (g[h//2]*g[2+h%2]*g[4+h%2])[:,None,:]*np.repeat(b,2,0)
            e /= e.sum(-1,keepdims=True)
            probs.append((p[:,:,None]*e).sum(1))
            p = np.einsum("bi,bij->bj",p*e[np.arange(len(seq)),:,v],t[v])
            p /= p.sum(1,keepdims=True)
            h = v
        return np.stack(probs,1)
    pred = reference(paths)
    np.testing.assert_allclose(np.array(net.predict(x)),pred,atol=2e-6)
    mass = np.take_along_axis(pred,paths[...,None],-1)[...,0].prod(1)
    np.testing.assert_allclose(mass.sum(),1,atol=1e-8)
    for pattern in ((None,)*5,(None,2,1,None,0),(2,None,None,0,None)):
        selected = mass.copy()
        for i,v in enumerate(pattern):
            if v is not None:
                selected[paths[:,i]!=v] = 0
        for i,v in enumerate(pattern):
            if v is None:
                y = np.bincount(paths[:,i],weights=selected)
                p = net.future(pattern[:i]).smooth(pattern[i+1:])
                np.testing.assert_allclose(np.array(p),y/y.sum(),atol=2e-6)
    y = paths[::47]
    stats = moments(net.params(),mx.array(np.vstack([np.full((1,len(y)),3,np.int32),y.T])))
    np.testing.assert_allclose(stats[-1].item(),np.log(mass[::47]).sum(),atol=2e-5)
    grads = [c-p*c.sum(-1,keepdims=True) for c,p in zip(stats[:5],net.params()[:5])]
    grads += [stats[5]-stats[6],stats[7]-stats[8]]
    def ll():
        return np.log(np.take_along_axis(reference(y),y[...,None],-1)).sum()
    worst = 0.
    for logit,grad in zip(theta,grads,strict=True):
        arr = np.array(grad)
        for idx in np.ndindex(arr.shape):
            old = logit[idx]
            logit[idx] = old+1e-5
            hi = ll()
            logit[idx] = old-1e-5
            worst = max(worst,abs((hi-ll())/2e-5-arr[idx]))
            logit[idx] = old
    assert worst<2e-5,worst
    net.value = net.value[:,::-1]
    assert np.max(abs(pred-np.array(net.predict(x))))>1e-4
    m = Register()
    assert sum(p.size for p in m.params())==120192
    y = np.random.default_rng(640).integers(1015,size=(32,64),dtype=np.int32)
    x = np.roll(y,1,axis=1)
    x[:,0] = m.bos
    p = np.array(m.predict(x))
    x[:,32:] = 3
    np.testing.assert_allclose(np.array(m.predict(x))[:,:32],p[:,:32],atol=1e-6)
    np.testing.assert_allclose(m.train(y,.1),np.log(np.take_along_axis(p,y[...,None],-1).astype(float)).sum(),atol=.003)
    assert abs(np.array(m.predict(x))[:,:32]-p[:,:32]).max()>.00001
    print("PASS independent 1024 strings, smooth, gradients, causal, value and update interventions",worst,flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    checks()
    out = data/"r64climb"
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert bos==1015 and int(lens[val].sum())==262007
    val = val.numpy().astype(np.int32)
    m = Register()
    steps = cache.stat().st_size//4096
    assert steps==48397
    elapsed = 0.
    with cache.open("rb") as train:
        for i in range(steps+1):
            if i in (0,256,1024,steps) or i%4096==0:
                bpb = evaluate(m,val)
                row = dict(step=i,tokens=i*2048,bpb=bpb,seconds=elapsed,peak_mib=mx.get_peak_memory()/2**20)
                print(row,flush=True)
                with (out/"curve.jsonl").open("a") as f:
                    print(json.dumps(row),file=f)
                tmp = out/"writing.npz"
                np.savez(tmp,step=i,**{k:np.array(p) for k,p in zip(FIELDS,m.params())})
                tmp.replace(out/"latest.npz")
            if i==steps:
                break
            y = np.fromfile(train,dtype="<u2",count=2048).astype(np.int32).reshape(32,64)
            start = time.perf_counter()
            m.train(y,.1*(1+i/128)**(-.55))
            elapsed += time.perf_counter()-start
    replay = Register()
    with np.load(out/"latest.npz",allow_pickle=False) as ck:
        assert ck["step"]==steps
        for name in FIELDS:
            np.testing.assert_array_equal(np.asarray(getattr(m,name)),ck[name])
            setattr(replay,name,mx.array(ck[name]))
    scores = {}
    for tag,j in (("trained",0),("no_write",2),("no_read",3)):
        q = np.array(m.query)
        if j:
            q[...,0] += q[...,j]
            q[...,j] = 0.
        replay.query = mx.array(q)
        value = evaluate(replay,val)
        if j==0:
            np.testing.assert_allclose(value,bpb,atol=1e-6)
        l = evaluate_horizons(replay,val.reshape(-1,80)[::10])
        scores[tag] = dict(bpb=float(value),bits=l.mean(0).tolist(),mean=float(l.mean()))
        print(tag,scores[tag],flush=True)
    (out/"results.json").write_text(json.dumps(scores,indent=2))
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]))
