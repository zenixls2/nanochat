"""Within-seed scatter diagnostics and unchanged R233 short-run controls."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,batches,check,digest,objective,optimizer,schedule,screen


def probe(p,decode,cache,ordered=False):
    check(p,decode)
    step=mx.compile(mx.value_and_grad(lambda w,x,y:objective(decode(w),x,y)))
    update=optimizer(p)[0]
    m=v=mx.zeros(785104)
    for i,(x,y) in enumerate(batches(cache),1):
        assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
        l,g=step(p,x,y)
        mx.eval(l,g)
        changed={}
        for _ in range(3):
            other,h=step(p,x,y)
            mx.eval(other,h)
            assert l.item()==other.item()
            for k in g:
                a,b=np.asarray(g[k]),np.asarray(h[k])
                if not np.array_equal(a,b):
                    np.testing.assert_allclose(a,b,atol=3e-5,rtol=3e-3)
                    changed[k]=max(changed.get(k,0.),float(np.max(np.abs(a-b))))
        print("same-state gradient differences",i,changed,flush=True)
        assert changed.keys() <= {"E","gate"}
        if ordered:
            assert not changed
        p,m,v=update(p,m,v,g,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.eval(p,m,v)
        if i==4:
            break


def ordered_check(p,decode,cache):
    from nanochat.cfn_wide import ordered_lookup
    rng=np.random.default_rng(249)
    for key in ("E","gate"):
        a=p[key]
        ids=rng.integers(len(a),size=(32,64),dtype=np.int32)
        ids[:,0]=0
        delta=rng.normal(size=(*ids.shape,a.shape[1])).astype("f")
        ref=np.zeros(a.shape,dtype=float)
        np.add.at(ref,ids,delta)
        grad=mx.grad(lambda t:mx.sum(ordered_lookup(t,mx.array(ids))*mx.array(delta)))(a)
        np.testing.assert_allclose(np.asarray(grad),ref,atol=3e-5,rtol=3e-3)
    x,y=next(batches(cache))
    def loss(w):
        return objective(w,x,y)
    z=decode(p)
    a,g=mx.value_and_grad(loss)(z)
    b,h=mx.value_and_grad(loss)(dict(z,ordered_lookup=mx.array(1.)))
    assert a.item()==b.item()
    for k in g:
        np.testing.assert_allclose(np.asarray(g[k]),np.asarray(h[k]),atol=3e-5,rtol=3e-3)
    print("PASS FP64 repeated-ID sums, identical forward CE, full gradients",flush=True)


def main(data,ordered):
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    mx.set_cache_limit(48<<20)
    init,decode=build(233)
    def wrap(d):
        return (lambda w:dict(d(w),ordered_lookup=mx.array(1.))) if ordered else d
    if ordered:
        ordered_check(init,decode,cache)
    probe(init,wrap(decode),cache,ordered)
    def matched(n):
        p,d=build(233)
        assert list(p)==list(init) and all(mx.array_equal(init[k],a).item() for k,a in p.items())
        return p,wrap(d)
    hashes=[]
    def inspect(p):
        sha=hashlib.sha256()
        for k in sorted(p):
            sha.update(np.asarray(p[k]).tobytes())
        hashes.append(sha.hexdigest())
        print("final raw FP32 SHA",hashes[-1],flush=True)
    scores=[]
    for i in range(5):
        mx.clear_cache()
        scores.append(screen(i,cache,matched,inspect_final=inspect).mean())
    print("distinct final weights",len(set(hashes)),flush=True)
    print("PASS fixed initialization; 5 repeats",scores,"mean",np.mean(scores),
          "sample sd",np.std(scores,ddof=1),"range",np.ptp(scores),flush=True)


if __name__=="__main__":
    assert sys.argv[2:] in ([],["ordered"])
    main(Path(sys.argv[1]),bool(sys.argv[2:]))
