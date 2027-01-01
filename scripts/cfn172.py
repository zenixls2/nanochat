"""R171-B: compare pulled-back group gradients at identical R161 predictions."""
from pathlib import Path
import sys
import numpy as np
import torch
import mlx.core as mx
from scripts.cfn169 import cf, load, expand, blocks, digest, loss, pull


def mul(a,b):
    z=0
    for _ in range(3):
        if b&1:
            z^=a
        b>>=1
        a=(a<<1)^(11 if a&4 else 0)
    return z


def trace(a):
    b=mul(a,a)
    return a^b^mul(b,b)


def bases():
    h=np.array([[(-1)**((i&j).bit_count()) for j in range(64)] for i in range(64)])/8
    q=np.array([h*np.array([(-1)**trace(mul(c,mul(x,y))) for x in range(8)
                            for y in range(8)]) for c in range(8)])
    for i in range(8):
        for j in range(8):
            np.testing.assert_array_equal(abs(q[i]@q[j].T),np.eye(64) if i==j else np.full((64,64),.125))
    return q


def split(g):
    c,d=np.ogrid[:8,:8]
    r=(c-d)%8
    signs=np.array([[(-1)**((int(i)&j).bit_count()) for i in row] for j,row in enumerate(r)])
    parts=g.reshape(8,48,8,12).transpose(0,2,1,3)[r,c]*signs[:,:,None,None]/np.sqrt(8)
    return parts.reshape(8,12,8,6,8).swapaxes(2,3).reshape(8,72,64)


def conflict(parts):
    a=parts.reshape(8,-1)
    return np.maximum(0,-np.triu(a@a.T,1)).sum()


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    q=bases()
    rng=np.random.default_rng(172)
    a=rng.normal(size=(72,64))
    b=rng.normal(size=(8,72,64))
    np.testing.assert_allclose(((a@q.transpose(0,2,1))*b).sum(),(a*(b@q).sum(0)).sum(),atol=1e-10)
    mode=cf.partition(data,"r161")
    assert mode==(data/"r161/head.bits").read_bytes()
    cf.check(mode,True,False)
    p=load(data,"r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471",cf.initial(mode))
    z=expand(p,mode)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    keys=["down"+s for s in "0123"]
    @mx.compile
    def gradient(w,x,y):
        g=mx.grad(loss)(w,x,y)
        return {k:g[k] for k in keys}
    results=[]
    for pair in np.arange(0,48000,75).reshape(20,16,2):
        for ids in pair.T:
            g={k:mx.zeros_like(z[k]) for k in keys}
            for i in ids:
                x,_,y=next(blocks(cache,int(i),int(i)+1,torch.Generator().manual_seed(83)))
                assert mx.array_equal(x[1:],y[:-1]).item() and (np.asarray(x[0])==1015).all()
                d=gradient(z,x,y)
                g={k:g[k]+d[k]/16 for k in keys}
                mx.eval(g)
            reverse=pull(p,mode,g)
            row=[]
            for k in keys:
                u=split(np.asarray(g[k],float))
                ref=u.sum(0).reshape(12,6,8,8).swapaxes(1,2).reshape(8,48,12)
                np.testing.assert_allclose(ref,np.asarray(reverse[k]),atol=1e-8,rtol=1e-5)
                v=u@q
                np.testing.assert_allclose((u*u).sum(),(v*v).sum(),rtol=1e-12)
                row.append([conflict(u),conflict(v)])
            results.append(row)
    scores=np.array(results).reshape(20,2,4,2).mean(1)
    print("PASS adjoint, same gradients, preserved energy, cross-group maximum 1/64")
    print("layers Walsh vs MUB",scores.mean(0))
    totals=scores.sum(1)
    draws=totals[rng.integers(20,size=(10000,20))].sum(1)
    print("MUB/Walsh",totals[:,1].sum()/totals[:,0].sum(),"paired CI",
          np.quantile(draws[:,1]/draws[:,0],[.025,.975]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
