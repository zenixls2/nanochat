"""Guarded R65 first-shard, frozen interventions and future tests."""
from itertools import product
import json
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_evidence import Evidence,FIELDS,expected
from scripts.srn_register_train import checks as register_checks
from scripts.srn_precision_train import evaluate
from scripts.srn_multihorizon_train import evaluate_horizons
from scripts.srn_climb import prepare,digest


def checks():
    register_checks()
    m = Evidence(4,2,2,3,length=3,channels=2)
    m.g = mx.array(np.random.default_rng(65).uniform(.25,1,m.g.shape).astype("f"))
    try:
        m.future([1,None,2])
    except ValueError:
        pass
    else:
        raise AssertionError("missing evidence accepted")
    prefix = [1,0,1]
    paths = np.array([prefix+list(row) for row in product(range(4),repeat=4)],np.int32)
    x = np.roll(paths,1,axis=1)
    x[:,0] = 3
    pred = np.array(m.predict(x))
    mass = np.take_along_axis(pred[:,3:],paths[:,3:,None],-1)[...,0].astype(float).prod(1)
    np.testing.assert_allclose(mass.sum(),1.,atol=2e-6)
    for pattern in [(None,)*4,(None,1,None,2),(0,None,1,None)]:
        selected = mass.copy()
        for i,v in enumerate(pattern):
            if v is not None:
                selected[paths[:,i+3]!=v] = 0
        for i,v in enumerate(pattern):
            if v is None:
                ref = np.bincount(paths[:,i+3],weights=selected)
                s = m.future([*prefix,*pattern[:i]])
                np.testing.assert_allclose(np.array(s.smooth(pattern[i+1:])),ref/ref.sum(),atol=2e-6)
    y = paths[::11]
    z = mx.array(np.vstack([np.full((1,len(y)),3,np.int32),y.T]))
    s = expected(m.params(),z,3)
    grads = [c-p*c.sum(-1,keepdims=True) for p,c in zip(m.params()[:5],s[:5])]
    grads += [s[5]-s[6],s[7]-s[8],s[9]-m.route*s[9].sum(-1,keepdims=True),s[10]-s[11],s[12]-s[13]]
    def ll():
        p = np.array(m.predict(x[::11])).astype(float)
        return np.log(np.take_along_axis(p,y[...,None],-1)).sum()
    np.testing.assert_allclose(ll(),s[-1].item(),atol=4e-5)
    worst = 0.
    for i,(name,grad) in enumerate(zip(FIELDS,grads,strict=True)):
        old = getattr(m,name)
        def perturb(d):
            p = mx.log(old)+mx.array(d)
            setattr(m,name,mx.softmax(p,axis=-1) if i<5 or i==7 else mx.exp(p))
            return ll()
        for idx in np.ndindex(old.shape):
            d = np.zeros(old.shape,np.float32)
            d[idx] = .01
            worst = max(worst,abs((perturb(d)-perturb(-d))/.02-grad[idx].item()))
        setattr(m,name,old)
    assert worst<.001,worst
    m = Evidence()
    assert sum(p.size for p in m.params())==122240
    y = np.random.default_rng(65).integers(1015,size=(32,64),dtype=np.int32)
    x = np.roll(y,1,axis=1)
    x[:,0] = m.bos
    p = np.array(m.predict(x))
    for i in (8,16,17,32):
        alt = x.copy()
        alt[:,i:] = 2
        np.testing.assert_allclose(np.array(m.predict(alt))[:,:i],p[:,:i],atol=1e-6)
    np.testing.assert_allclose(np.array(m.future(y[0,:25]).next()),p[0,25],atol=2e-6)
    m.rotate = True
    alt = np.array(m.predict(x))
    np.testing.assert_array_equal(alt[:,:16],p[:,:16])
    assert abs(alt[:,16:]-p[:,16:]).max()>1e-5
    m.rotate = False
    np.testing.assert_allclose(m.train(y,.1),np.log(np.take_along_axis(p,y[...,None],-1).astype(float)).sum(),atol=.003)
    assert abs(np.array(m.predict(x))-p).max()>.00001
    print("PASS R65 full prefix, 256 paths, smoothing, 10 score blocks, tape intervention, causal and update",worst,flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    checks()
    out = data/"r65climb"
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert bos==1015 and int(lens[val].sum())==262007
    val = val.numpy().astype(np.int32)
    m = Evidence()
    steps = cache.stat().st_size//4096
    assert steps==48397
    elapsed = 0.
    with cache.open("rb") as train:
        for i in range(steps+1):
            if i in (0,256,1024,steps) or i%4096==0:
                bpb = float(evaluate(m,val))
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
    replay = Evidence()
    with np.load(out/"latest.npz",allow_pickle=False) as ck:
        assert ck["step"]==steps
        for name in FIELDS:
            np.testing.assert_array_equal(np.asarray(getattr(m,name)),ck[name])
            setattr(replay,name,mx.array(ck[name]))
    scores = {}
    print("query mean tape mass",float((1-np.asarray(m.route)[val[:,15:-1],0]).mean()))
    for tag in ("trained","rotate","off"):
        replay.rotate = tag=="rotate"
        if tag=="off":
            replay.route = mx.zeros_like(m.route).at[:,0].add(mx.ones((m.v,)))
        value = float(evaluate(replay,val))
        if tag=="trained":
            np.testing.assert_allclose(value,bpb,atol=1e-6)
        l = evaluate_horizons(replay,val.reshape(-1,80)[::10])
        scores[tag] = dict(bpb=value,bits=l.mean(0).tolist(),mean=float(l.mean()))
        print(tag,scores[tag],flush=True)
    (out/"results.json").write_text(json.dumps(scores,indent=2))
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]))
