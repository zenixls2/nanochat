"""Frozen R104 geometry. No parameter export, training or validation."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn107_audit import load
from scripts.cfn_r104 import check,initial,predict,loss,compare
from scripts.srn_r93_control import digest
from nanochat.cfn_walsh_metal import mapping


def layout(k,w):
    a,b=w.shape
    i,j=a//8,b//8
    n=int(k[-1]) if k.startswith(("lag","src","glu")) else 0
    kind=next((s for s in ("glu","src") if k.startswith(s)),
              "xor8" if k.startswith("read") else "plain")
    for _ in range(n):
        w=w.reshape(12,8,b).transpose(1,0,2).reshape(a,b)
    if kind=="glu":
        w=w.reshape(a,2,8,-1).transpose(0,2,1,3).reshape(a,b)
    if kind=="src":
        w=np.concatenate([t.reshape(a,8,-1) for t in np.split(w,[16,32,48,64],1)],2).reshape(a,b)
    r,c=np.indices((8,8))
    s=np.array([[(-1)**((x&y).bit_count()) for y in range(8)] for x in range(8)])
    d=r^c if kind=="xor8" else (c-r)%8
    q=(np.eye(8)[d]*s[:,:,None]).reshape(64,8)/np.sqrt(8)
    return w.reshape(8,i,8,j).transpose(0,2,1,3).reshape(64,i*j),q,(i,j,n,kind)


def gram_stats(g):
    e=np.linalg.eigvalsh(g)
    assert e.min()>-1e-8 and e.sum()>0
    cos=g/np.sqrt(np.outer(g.diagonal(),g.diagonal()))
    return np.array([e.sum()**2/(e@e),np.mean(cos[np.triu_indices(len(g),1)]**2)**.5])


def main(data):
    mx.set_cache_limit(48<<20)
    check()
    p=load(data,"r104full","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8",initial())
    path=data/"r93control/train.u16"
    assert digest(path)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    raw=np.fromfile(path,"<u2",32*64).astype("i").reshape(32,64)
    assert raw.max()<1015
    keys=sorted(k for k in p if k.startswith(("read","lag","src","glu","down","out","other")))
    assert len(keys)==20
    print("R104 fraction retained: fixed Walsh, best rank8, equal-storage rank and fraction")
    for k in keys:
        w,q,args=layout(k,np.asarray(p[k],float))
        i,j,_,_=args
        t=np.random.default_rng(124).normal(size=(8,i,j)).astype("f")
        back=layout(k,np.asarray(mapping(*args)(mx.array(t))))[0]
        np.testing.assert_allclose(back,q@t.reshape(8,-1),atol=3e-7)
        np.testing.assert_allclose(q.T@q,np.eye(8),atol=1e-14)
        eig=np.linalg.eigvalsh(w@w.T)[::-1]
        f=np.cumsum(eig)/eig.sum()
        fixed=np.linalg.norm(q.T@w)**2/eig.sum()
        rank=8*i*j//(64+i*j)
        assert 0<=fixed<=f[7]+1e-10 and abs(f[-1]-1)<1e-10
        print(k,round(fixed,4),round(f[7],4),rank,round(f[rank-1],4))
    for k,r in (("E",40),("gate",5)):
        s=np.linalg.svd(np.asarray(p[k],float),compute_uv=False)**2
        print(k,r,"SVD fraction",s[:r].sum()/s.sum())
    # Per-sequence score Gram (empirical Fisher proxy), no held-out examples.
    grads={k:[] for k in keys}
    for row in raw:
        y=mx.array(row[:,None])
        x=mx.concatenate([mx.full((1,1),1015),y[:-1]])
        l,g=mx.value_and_grad(loss)(p,x,y)
        ref=-mx.log(mx.take_along_axis(predict(p,x),y.T[...,None],-1)).mean()
        compare(l,ref,2e-5,0)
        mx.eval(g)
        for k in keys:
            grads[k].append(np.asarray(g[k],float))
    for family in ("glu","down","lag","src","read","out","other"):
        full=np.zeros((32,32))
        fixed=np.zeros_like(full)
        for k in keys:
            if not k.startswith(family):
                continue
            w,q,_=layout(k,grads[k][0])
            a=np.stack([layout(k,g)[0] for g in grads[k]])
            for gram,arr in ((full,a),(fixed,q.T@a)):
                z=arr.reshape(32,-1)
                gram+=z@z.T
        assert np.linalg.eigvalsh(full-fixed).min()>-1e-8
        print(family,"score energy retained",round(fixed.trace()/full.trace(),4),
              "PR/RMS cosine full -> fixed",gram_stats(full),gram_stats(fixed))
    print("PASS R104 FP64 projection vs Metal, shifted training scores, Gram contraction")


if __name__=="__main__":
    main(Path(sys.argv[1]))
