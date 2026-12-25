"""R62 paired continuation with identity-checked R61 data and checkpoints."""
import json
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_multihorizon import HORIZONS,score,update
from nanochat.srn_precision import Precision
from scripts.srn_precision_train import evaluate
from scripts.srn_precision_checks import check
from scripts.srn_future_checks import verify
from scripts.srn_climb import prepare,digest


FIELDS = ("pi","a","b","g")


def controls():
    check()
    verify()
    net = Precision(4,2,2,3,extra=2)
    net.g = mx.array(np.random.default_rng(1).uniform(.15,1,net.g.shape).astype("f"))
    prefix = [0,2,1]
    labels = {1:2,2:1,4:0}
    # A dense FP64 reference on the product space, with no shared adjoint.
    logits = [np.log(np.asarray(getattr(net,k),dtype=float)) for k in FIELDS]
    def objective():
        i,a,b,g = [np.exp(l) for l in logits]
        i /= i.sum(-1,keepdims=True)
        a /= a.sum(-1,keepdims=True)
        p = np.kron(*a)
        t = .5*np.linalg.solve(np.eye(4)-.5*p,p)
        u = (b[0,:,None]*b[1,None,:]).reshape(4,4)
        gates = np.prod([g[idx] for idx in net.addresses(np.arange(4))],axis=0)
        e = gates[:,None,:]*u[None,:,:]
        e /= e.sum(-1,keepdims=True)
        kernel = (e[:,:,:,None]*t[None,:,None,:]).reshape(16,16)
        w = np.zeros((4,4))
        w[3] = np.kron(*i)
        for v in prefix:
            w = (w.ravel()@kernel).reshape(4,4)
            w[np.arange(4)!=v] = 0
            w /= w.sum()
        return np.mean([np.log((w.ravel()@np.linalg.matrix_power(kernel,k)).reshape(4,4)[v].sum())
                        for k,v in labels.items()])
    val,*grad = score(net,prefix,labels)
    np.testing.assert_allclose(val.item(),objective(),atol=1e-6)
    worst = 0
    single = [score(net,prefix,{k:v}) for k,v in labels.items()]
    for f,(l,d) in enumerate(zip(logits,grad,strict=True)):
        np.testing.assert_allclose(np.array(d),np.mean([np.array(s[f+1]) for s in single],0),atol=3e-6)
        ref = np.zeros_like(l)
        for j in np.ndindex(l.shape):
            old = l[j]
            l[j] = old+1e-5
            hi = objective()
            l[j] = old-1e-5
            ref[j] = (hi-objective())/2e-5
            l[j] = old
        worst = max(worst,float(abs(ref-np.asarray(d)).max()))
    assert worst<1e-5
    update(net,prefix,labels,.01)
    assert score(net,prefix,labels)[0].item()>val.item()
    print("PASS conditional prefix, independent endpoints, logit differences",worst,flush=True)


def load(path):
    m = Precision()
    with np.load(path,allow_pickle=False) as f:
        assert f["rho"]==m.rho and f["tol"]==m.tol
        for name in FIELDS:
            assert f[name].shape==getattr(m,name).shape
            setattr(m,name,mx.array(f[name]))
    return m


def evaluate_horizons(m,windows):
    losses = []
    for w in windows:
        s = m.future(w[:16])
        row = []
        prev = 1
        for k in HORIZONS:
            s.skip(k-prev)
            p = np.asarray(s.next())
            assert p.min()>0 and abs(p.sum()-1)<1e-5
            row.append(-np.log2(float(p[w[15+k]])))
            prev = k
        losses.append(row)
    return np.array(losses)


def main(data,control=False):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(2)
    controls()
    parent = data/"r61climb/latest.npz"
    assert digest(parent)=="81f91385714cda22510063d57a18c49e73118efa2d05b5cedfbcf84ff32ab39f"
    out = data/("r62control" if control else "r62climb")
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert bos==1015 and int(lens[val].sum())==262007
    val = val.numpy().astype(np.int32)
    valid = val.reshape(-1,80)[::10].copy()
    offsets = np.random.default_rng(62).choice(99117056//80,512,replace=False)
    train = np.empty((len(offsets),80),np.int32)
    with cache.open("rb") as f:
        for j,r in enumerate(offsets):
            f.seek(int(r)*160)
            train[j] = np.fromfile(f,dtype="<u2",count=80)
    assert train.max()<bos
    result = {}
    losses = {}
    experiments = ([("base",(),0.),("equalFirst",(1,),.2/7),
                    ("one",(1,),.01),("multi",HORIZONS,.01)] if control else
                   [("base",(),0.),("one",(1,),.2),("multi",HORIZONS,.2)])
    for tag,hs,rate in experiments:
        m = load(parent)
        t = time.perf_counter()
        if hs:
            for i,row in enumerate(train):
                update(m,row[:16],{k:int(row[15+k]) for k in hs},rate/(1+i/256)**.5)
            path = out/(tag+".npz")
            np.savez(path,rho=m.rho,tol=m.tol,**{k:np.array(getattr(m,k)) for k in FIELDS})
            replay = load(path)
            for k in FIELDS:
                np.testing.assert_array_equal(np.array(getattr(m,k)),np.array(getattr(replay,k)))
            m = replay
        seconds = time.perf_counter()-t
        bpb = evaluate(m,val)
        if tag=="base":
            assert abs(bpb-3.089545234923418)<1e-6
        l = evaluate_horizons(m,valid)
        losses[tag] = l
        d = (l-losses["base"]).mean(1)
        print("paired vs base",d.mean(),"nominal SE",d.std(ddof=1)/np.sqrt(len(d)))
        result[tag] = dict(seconds=seconds,bpb=float(bpb),bits=l.mean(0).tolist(),mean=float(l.mean()))
        print(tag,result[tag],flush=True)
    diff = (losses["multi"]-losses["one"]).mean(1)
    print("paired multi-one bits",diff.mean(),"nominal SE",diff.std(ddof=1)/np.sqrt(len(diff)),
          "n",len(diff),"MLX peak MiB",mx.get_peak_memory()/2**20)
    np.savez(out/"losses.npz",offsets=offsets,**losses)
    (out/"results.json").write_text(json.dumps(result,indent=2))
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:]==["--control"])
