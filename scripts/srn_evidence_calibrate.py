"""Re-estimate only read probabilities; preserve within-memory channel odds."""
from pathlib import Path
import sys
import json
import numpy as np
import mlx.core as mx
import torch
from nanochat.srn_evidence import Evidence,FIELDS,expected
from scripts.srn_evidence_train import checks
from scripts.srn_precision_train import evaluate
from scripts.srn_multihorizon_train import evaluate_horizons
from scripts.srn_climb import prepare,digest


@mx.compile
def counts(params,y):
    s = expected(params,y,16)
    return s[9],s[-1]


def fit(m,train):
    # One prior per binary outcome per complete sweep. No missing-row updates.
    channel = m.route[:,1:]/m.route[:,1:].sum(-1,keepdims=True)
    for _ in range(6):
        total = mx.zeros_like(m.route)
        ll = mx.array(0.)
        for start in range(0,len(train),64):
            y = mx.array(train[start:start+64].T.copy())
            x = mx.concatenate([mx.full((1,y.shape[1]),m.bos),y])
            c,l = counts(m.params(),x)
            total,ll = total+c,ll+l
            mx.eval(total,ll)
        n = total.sum(-1,keepdims=True)
        read = (total[:,1:].sum(-1,keepdims=True)+.01)/(n+.1)
        m.route = mx.where(n>0,mx.concatenate([1-read,channel*read],axis=-1),m.route)
        assert np.isfinite(ll.item()) and np.all(np.isfinite(np.array(m.route)))
        np.testing.assert_allclose(np.asarray(m.route.sum(-1)),1,atol=1e-6)
        print("train log likelihood",ll.item(),flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    checks()
    root = data/"r65climb"
    parent = root/"latest.npz"
    sha = digest(parent)
    assert sha=="0a836069610451730096d867fd2d1d5bce5a38cf1b7c68808a285922ac31e245"
    m = Evidence()
    with np.load(parent,allow_pickle=False) as f:
        assert f["step"]==48397
        for name in FIELDS:
            setattr(m,name,mx.array(f[name]))
    out = data/"r65cal"
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert bos==1015 and int(lens[val].sum())==262007
    val = val.numpy().astype(np.int32)
    ids = np.random.default_rng(65).choice(99117056//64,16384,replace=False)
    train = np.empty((len(ids),64),np.int32)
    with cache.open("rb") as f:
        for i,j in enumerate(ids):
            f.seek(int(j)*128)
            train[i] = np.fromfile(f,dtype="<u2",count=64)
    assert train.max()<bos
    fixed = [np.array(p) for p in m.params()]
    fit(m,train)
    for k,x,p in zip(FIELDS,fixed,m.params(),strict=True):
        if k!="route":
            np.testing.assert_array_equal(x,np.array(p))
    assert abs(fixed[7]-np.array(m.route)).max()>.001
    np.savez(out/"route.npz",route=np.array(m.route),parent=sha)
    with np.load(out/"route.npz",allow_pickle=False) as f:
        assert f["parent"]==sha
        np.testing.assert_array_equal(np.array(m.route),f["route"])
        route = mx.array(f["route"])
    results = {}
    for tag in ("original","calibrated","rotate","off"):
        m.rotate = tag=="rotate"
        m.route = mx.array(fixed[7]) if tag=="original" else route
        if tag=="off":
            m.route = mx.zeros_like(route).at[:,0].add(mx.ones((m.v,)))
        bpb = float(evaluate(m,val))
        if tag=="original":
            np.testing.assert_allclose(bpb,3.1913573725760607,atol=1e-6)
        l = evaluate_horizons(m,val.reshape(-1,80)[::10])
        results[tag] = dict(bpb=bpb,mean=float(l.mean()),bits=l.mean(0).tolist(),
                            read=float((1-np.asarray(m.route)[val[:,15:-1],0]).mean()))
        print(tag,results[tag],flush=True)
    (out/"results.json").write_text(json.dumps(results,indent=2))
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]))
