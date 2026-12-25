"""Guarded full-future checks and optional R61 distribution export."""
import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import mlx.core as mx
import numpy as np
from nanochat.srn_precision import Precision
from scripts.srn_precision_checks import check
from scripts.srn_climb import digest
from scripts.srn_bpe import restore


def verify():
    # Evaluate all complete strings with the original teacher-forced
    # predictor. No Future functions participate in the reference sum.
    m = Precision(4,2,2,3,extra=2)
    m.g = mx.array(np.random.default_rng(62).uniform(.07,1,m.g.shape).astype("f"))
    paths = np.array(list(product(range(4),repeat=5)),dtype=np.int32)
    x = np.roll(paths,1,axis=1)
    x[:,0] = m.bos
    prob = np.asarray(m.predict(x)).astype(float)
    mass = np.take_along_axis(prob,paths[...,None],axis=2)[...,0].prod(1)
    np.testing.assert_allclose(mass.sum(),1.,atol=2e-6)
    worst = 0.
    for pattern in [(None,)*5,(1,None,None,2,None),(None,2,1,None,3),(1,0,None,3,0)]:
        for i,y in enumerate(pattern):
            if y is not None:
                continue
            s = m.future(pattern[:i])
            before = np.array(s.next())
            for right in [(),pattern[i+1:]]:
                selected = mass.copy()
                for j,tok in enumerate((*pattern[:i],None,*right)):
                    if tok is not None:
                        selected[paths[:,j]!=tok] = 0
                ref = np.bincount(paths[:,i],weights=selected)
                ref /= ref.sum()
                got = np.array(s.smooth(right)) if right else before
                worst = max(worst,float(abs(got-ref).max()))
                np.testing.assert_allclose(got,ref,atol=2e-6)
            np.testing.assert_array_equal(before,np.array(s.next()))
    s = m.future([1])
    old = np.array(s.horizon(4))
    m.b = mx.ones_like(m.b)
    assert abs(old-np.asarray(m.future([1]).horizon(4))).max()>.001
    np.testing.assert_array_equal(old,np.asarray(s.horizon(4)))
    print("PASS 1024 strings, missing/observed interleaving, smoothing, snapshot, intervention; max",worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--prompt",default="The capital of France is")
    ap.add_argument("--save",type=Path)
    args = ap.parse_args()
    mx.set_cache_limit(48<<20)
    check()
    verify()
    root = args.root
    assert digest(root/"latest.npz")=="81f91385714cda22510063d57a18c49e73118efa2d05b5cedfbcf84ff32ab39f"
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    net = Precision()
    with np.load(root/"latest.npz",allow_pickle=False) as f:
        assert int(f["step"])==48397 and f["tol"]==net.tol and f["rho"]==net.rho
        for k in ("pi","a","b","g"):
            setattr(net,k,mx.array(f[k]))
    tok = restore(root/"bpe.json")
    ids = tok.encode(args.prompt)
    if len(ids)>1024:
        raise ValueError("prompt too long for this check")
    prefix = np.array([net.bos,*ids],np.int32)
    pred = np.asarray(net.predict(prefix[None]))[0,-1]
    state = net.future(ids)
    np.testing.assert_allclose(np.array(state.next()),pred,atol=1e-6)
    # Sum the complete 1024-way tree at depth two via independent prefixes.
    pair = np.zeros((net.v,net.v),float)
    for start in range(0,net.v,16):
        x = np.empty((16,len(prefix)+1),dtype=np.int32)
        x[:,:-1] = prefix
        x[:,-1] = np.arange(start,start+16)
        pair[start:start+16] = np.asarray(net.predict(x))[:,-1]*pred[start:start+16,None]
    h2 = np.asarray(state.horizon(2))
    np.testing.assert_allclose(h2,pair.sum(0),atol=1e-6)
    token = 0  # fixed right-side evidence for this diagnostic only
    ref = pair[:,token]/pair[:,token].sum()
    np.testing.assert_allclose(np.asarray(state.smooth([token])),ref,atol=1e-6)
    print("PASS checkpoint: one-step, 1024² paths, bridge; horizon-2 TV",abs(h2-pair.sum(0)).sum()/2)
    rows = {}
    start = perf_counter()
    for i in range(1,65):
        if i in (1,2,4,8,16,32,64):
            p = np.array(state.next())
            assert p.min()>0 and abs(p.sum()-1)<1e-5
            rows[f"h{i}"] = p
            print(i,"support",np.count_nonzero(p),"TV from h1",abs(p-pred).sum()/2)
        if i<64:
            state.skip()
    print("63 skips + readouts ms",(perf_counter()-start)*1000,
          "joint bytes",state.w.nbytes,"MLX peak MiB",mx.get_peak_memory()/2**20)
    if args.save:
        with args.save.open("xb") as f:
            np.savez(f,prefix=prefix[1:],**rows)


if __name__=="__main__":
    main()
