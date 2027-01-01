"""Frozen R161: split-sample FFN gradient alignment, training shard only."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from scripts.cfn135 import cf, expand, pull, loss
from scripts.cfn107_audit import load
from scripts.srn_r93_control import blocks, digest, compare


def pieces(d):
    for s in "0123":
        yield from mx.split(d["glu"+s],2,-1)
        yield d["down"+s]


def inner(a,b):
    return mx.stack([(x*y).sum() for x,y in zip(pieces(a),pieces(b))])


def main(data,exchange=False):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    mode=cf.partition(data,"r161")
    assert mode==(data/"r161/head.bits").read_bytes()
    cf.check(mode,True,False)
    p=load(data,"r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471",cf.initial(mode))
    z=expand(p,mode)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    keys=[k for k in z if k.startswith(("glu","down"))]
    assert len(keys)==8
    @mx.compile
    def gradient(w,x,y):
        g=mx.grad(loss)(w,x,y)
        return {k:g[k] for k in keys}

    def project(g):
        compact=pull(p,mode,g)
        full=expand({**p,**{k:compact[k] for k in keys}},mode)
        a={k:full[k] for k in keys}
        b={k:g[k]-a[k] for k in keys}
        norm=inner(g,g)
        assert mx.min(norm).item()>0
        compare((inner(a,a)+inner(b,b))/norm,mx.ones_like(norm),2e-5,0)
        compare(inner(a,b)/norm,mx.zeros_like(norm),2e-5,0)
        return a,b

    # Disjoint, interleaved batches across the full training order.
    starts=np.arange(0,48000,75).reshape(20,16,2)
    assert np.unique(starts).size==640
    stats=[]
    for pair in starts:
        arms=[]
        for ids in pair.T:
            g={k:mx.zeros_like(z[k]) for k in keys}
            for i in ids:
                x,_,y=next(blocks(cache,int(i),int(i)+1,torch.Generator().manual_seed(83)))
                assert mx.array_equal(x[1:],y[:-1]).item() and (np.asarray(x[0])==1015).all()
                d=gradient(z,x,y)
                if i==0:
                    direct=mx.grad(lambda w:loss(expand(w,mode),x,y))(p)
                    back=pull(p,mode,d)
                    for k in keys:
                        compare(direct[k],back[k],8e-6,3e-3)
                g={k:g[k]+d[k]/len(ids) for k in keys}
                mx.eval(g)
            if exchange:
                arms.append(g)
            else:
                arms.append(project(g))
        if exchange:
            from scripts.cfn173 import gains
            stats.append(gains(p,mode,*arms))
            continue
        stats.append([[np.asarray(inner(a,b)),np.asarray((inner(a,a)+inner(b,b))/2)]
                      for a,b in zip(*arms)])
    stats=np.asarray(stats,dtype=float)
    if exchange:
        from scripts.cfn173 import select
        return select(stats)
    assert np.isfinite(stats).all() and stats.shape==(20,2,2,12)
    print("PASS frozen training only, shifted, adjoint and orthogonal split")
    for j in range(12):
        cross=stats[:,:,0,j]
        energy=stats[:,:,1,j]
        print(j//3,("gate","value","down")[j%3],"cross in/out",cross.mean(0),
              "alignment",cross.mean(0)/energy.mean(0),"positive pairs",(cross>0).sum(0))


if __name__=="__main__":
    assert sys.argv[2:] in ([],["exchange"])
    main(Path(sys.argv[1]),sys.argv[2:]==["exchange"])
