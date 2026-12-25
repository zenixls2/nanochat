"""Guarded R63 frozen-base transition ablations on ClimbMix."""
import json
from pathlib import Path
import sys
import time
from itertools import product
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_precision import Precision
from nanochat.srn_transport import Transport
from scripts.srn_multihorizon_train import load,evaluate_horizons
from scripts.srn_precision_train import evaluate
from scripts.srn_climb import prepare,digest


def checks():
    base = Precision(4,2,2,3,extra=2)
    m = Transport(base)
    rng = np.random.default_rng(63)
    def random(shape):
        r = rng.uniform(.1,1,shape)
        return mx.array((r/r.sum(-1,keepdims=True)).astype("f"))
    m.mix,m.rows = random(m.mix.shape),random(m.rows.shape)
    op = m.op
    a,b,c = np.asarray(m.mix).T
    r = np.array([np.kron(*np.asarray(m.rows)[:,v]) for v in range(4)])
    t = a[:,None,None]*np.eye(4)+b[:,None,None]*np.array(op.t)+c[:,None,None]*r[:,None,:]
    paths = np.array(list(product(range(4),repeat=5)),dtype=np.int32)
    x = np.roll(paths,1,axis=1)
    x[:,0] = 3
    pred = np.array(m.predict(x))
    p = np.broadcast_to(np.array(op.w),(len(x),4))
    mass = np.ones(len(x))
    for i,v in enumerate(paths.T):
        e = np.array(op.u)[None,:,:]*np.array(op.g)[x[:,i],None,:]
        e /= e.sum(-1,keepdims=True)
        ref = (p[:,:,None]*e).sum(1)
        np.testing.assert_allclose(pred[:,i],ref,atol=1e-6)
        mass *= ref[np.arange(len(x)),v]
        p = np.einsum("bi,bij->bj",p*e[np.arange(len(x)),:,v],t[v])
        p /= p.sum(-1,keepdims=True)
    np.testing.assert_allclose(mass.sum(),1,atol=1e-6)
    for pattern in [(None,)*5,(1,None,None,2,None),(None,2,1,None,3)]:
        for i,v in enumerate(pattern):
            if v is not None:
                continue
            selected = mass.copy()
            for j,k in enumerate(pattern):
                if k is not None:
                    selected[paths[:,j]!=k] = 0
            ref = np.bincount(paths[:,i],weights=selected)
            np.testing.assert_allclose(np.array(m.future(pattern[:i]).smooth(pattern[i+1:])),ref/ref.sum(),atol=2e-6)
    y = paths[::31]
    g,w,ll = m.counts(y)
    np.testing.assert_allclose(ll.item(),np.log(mass[::31]).sum(),atol=5e-5)
    np.testing.assert_allclose(g.sum().item(),len(y)*4,atol=1e-4)
    np.testing.assert_allclose(np.array(w.sum(-1)),np.stack([np.array(g[:,2])]*2),atol=1e-4)
    # Finite differences through independent shifted scoring for every gate and write logit.
    worst = 0.
    for key,counts in (("mix",g),("rows",w)):
        old = getattr(m,key)
        grad = np.array(counts-old*counts.sum(-1,keepdims=True))
        def likelihood(change):
            setattr(m,key,mx.softmax(mx.log(old)+mx.array(change),axis=-1))
            probs = np.array(m.predict(x[::31])).astype(float)
            return np.log(np.take_along_axis(probs,y[...,None],-1)).sum()
        for idx in np.ndindex(old.shape):
            d = np.zeros(old.shape,np.float32)
            d[idx] = .01
            worst = max(worst,abs((likelihood(d)-likelihood(-d))/.02-grad[idx]))
        setattr(m,key,old)
    assert worst<.001,worst
    alt = x[:32].copy()
    alt[:,3:] = 2
    np.testing.assert_allclose(np.array(m.predict(alt))[:,:3],pred[:32,:3],atol=1e-6)
    m.mix = mx.broadcast_to(mx.array([0.,1.,0.]),m.mix.shape)
    np.testing.assert_allclose(np.array(m.predict(x)),np.array(base.predict(x)),atol=1e-6)
    assert abs(pred-np.array(m.predict(x))).max()>.001
    print("PASS 1024 paths, causal, smoothing, intervention, R61 limit, score error",worst,flush=True)


def main(data):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(2)
    checks()
    parent = data/"r61climb/latest.npz"
    assert digest(parent)=="81f91385714cda22510063d57a18c49e73118efa2d05b5cedfbcf84ff32ab39f"
    base = load(parent)
    out = data/"r63climb"
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert bos==1015 and int(lens[val].sum())==262007
    val = val.numpy().astype(np.int32)
    ids = np.random.default_rng(63).choice(99117056//64,4096,replace=False)
    with cache.open("rb") as f:
        train = np.empty((len(ids),64),np.int32)
        for i,j in enumerate(ids):
            f.seek(int(j)*128)
            train[i] = np.fromfile(f,dtype="<u2",count=64)
    assert train.max()<bos
    results,losses = {},{}
    for mode in ("base","hold","write","both"):
        m = base
        stats = {}
        if mode!="base":
            m = Transport(base,mode)
            start = time.perf_counter()
            stats["training_ll"] = [m.fit(train) for _ in range(6)]
            stats["seconds"] = time.perf_counter()-start
            path = out/(mode+".npz")
            np.savez(path,mix=np.array(m.mix),rows=np.array(m.rows),base_sha=digest(parent))
            replay = Transport(base,mode)
            with np.load(path,allow_pickle=False) as ck:
                assert ck["base_sha"]==digest(parent)
                replay.mix,replay.rows = mx.array(ck["mix"]),mx.array(ck["rows"])
            shifted = np.roll(train[:8],1,axis=1)
            shifted[:,0] = bos
            np.testing.assert_array_equal(np.array(m.predict(shifted)),np.array(replay.predict(shifted)))
            m = replay
            stats["gates"] = np.asarray(m.mix)[train[:,:-1]].mean((0,1),dtype=float).tolist()
        stats["bpb"] = float(evaluate(m,val))
        if mode=="base":
            assert abs(stats["bpb"]-3.089545234923418)<1e-6
        l = evaluate_horizons(m,val.reshape(-1,80)[::10])
        losses[mode] = l
        stats.update(bits=l.mean(0).tolist(),mean=float(l.mean()))
        results[mode] = stats
        print(mode,stats,flush=True)
    np.savez(out/"losses.npz",**losses)
    (out/"results.json").write_text(json.dumps(results,indent=2))
    print("MLX peak MiB",mx.get_peak_memory()/2**20)
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]))
