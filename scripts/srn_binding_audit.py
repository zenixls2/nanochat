"""Frozen R61: TV on single-coordinate and zero-marginal pair contrasts."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.srn_precision_checks import check
from scripts.srn_climb import digest
from scripts.srn_multihorizon_train import load


def pairs(n):
    i,j = np.triu_indices(n,1)
    return np.eye(n)[i]-np.eye(n)[j]


def report(a,b,rho):
    n = len(a)
    p = np.kron(a,b)
    t = rho*np.linalg.solve(np.eye(n*n)-(1-rho)*p,p)
    np.testing.assert_allclose(t.sum(1),1,atol=1e-12)
    assert t.min()>=0
    c = pairs(n)
    # Each row = half a checkerboard: positive and negative parts
    # are probability distributions with identical coordinate marginals.
    h = .5*np.kron(c,c)
    np.testing.assert_array_equal(h.reshape(-1,n,n).sum(1),0.)
    np.testing.assert_array_equal(h.reshape(-1,n,n).sum(2),0.)
    # Subtract a common kernel row before powers: exact on mass-zero
    # directions. Reproject checkerboards to suppress floating drift.
    da,db = c,c
    kernels = [rho*np.linalg.solve(np.eye(n)-(1-rho)*x,x) for x in (a,b)]
    ka,kb = [x-x[:1] for x in kernels]
    kt = t-t[:1]
    def tv(x):
        return .5*abs(x).sum(1).max()
    for step in range(1,17):
        da,db = da@ka,db@kb
        y = (h@kt).reshape(-1,n,n)
        y -= y.mean(1,keepdims=True)
        y -= y.mean(2,keepdims=True)
        h = y.reshape(-1,n*n)
        if rho==1:
            np.testing.assert_allclose(tv(h),tv(da)*tv(db),rtol=1e-8,atol=1e-15)
        if step in (1,2,4,8,16):
            print("rho",rho,"step",step,"max TV A/B/pair",*(f"{tv(x):.7g}" for x in (da,db,h)))
    return t


def main(data):
    check()
    mx.set_cache_limit(48<<20)
    path = data/"r61climb/latest.npz"
    assert digest(path)=="81f91385714cda22510063d57a18c49e73118efa2d05b5cedfbcf84ff32ab39f"
    m = load(path)
    a = np.asarray(m.a,dtype=float)
    assert a.shape==(2,16,16) and a.min()>0 and m.rho==.5
    np.testing.assert_allclose(a.sum(-1),1,atol=1e-5)
    a = a/a.sum(-1,keepdims=True)
    # Match the deployed MLX kernels up to FP32 and geometric tail error.
    for rho in (1.,.5):
        m.rho = rho
        t = report(*a,rho)
        np.testing.assert_allclose(t,np.asarray(m.future().t),atol=2e-6)
    print("PASS pinned R61, both MLX transitions and product TV identity")


if __name__=="__main__":
    main(Path(sys.argv[1]))
