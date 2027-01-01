"""Training-only first-order prediction of R161 within-layer allocation gains."""
from itertools import permutations
import numpy as np
from scripts.cfn169 import pieces,pull

arms=list(permutations(range(3),2))


def copies(g,j):
    a=np.asarray(g,dtype=float)
    if j%3!=2:
        for _ in range(j//3):
            a=a.reshape(12,8,-1).swapaxes(0,1).reshape(96,384)
    i,n=(48,12) if j%3==2 else (12,48)
    c,d=np.ogrid[:8,:8]
    r=(c-d)%8
    sign=np.array([[(-1)**((int(k)&l).bit_count()) for k in row] for l,row in enumerate(r)])
    x=a.reshape(8,i,8,n).transpose(0,2,1,3)[r,c]
    return (x*sign[:,:,None,None]).reshape(8,-1)


def gains(p,mode,a,b):
    base=np.ones(8)/np.sqrt(8)
    extra=base*np.repeat([1.,-1.],4)
    np.testing.assert_allclose(np.stack([base,extra])@np.stack([base,extra]).T,np.eye(2),atol=1e-14)
    aa=pull(p,mode,a)
    bb=pull(p,mode,b)
    def compact(g):
        for s in "0123":
            yield from np.split(np.asarray(g["glu"+s]),2,-1)
            yield np.asarray(g["down"+s])
    sums=[]
    for j,(x,y,u,v) in enumerate(zip(pieces(a),pieces(b),compact(aa),compact(bb),strict=True)):
        x,y=copies(x,j),copies(y,j)
        for z,w in ((x,u),(y,v)):
            np.testing.assert_allclose(base@z,w.ravel(),atol=2e-8,rtol=2e-5)
        x,y=x[:,::8],y[:,::8]
        assert x.shape==y.shape==(8,576)
        row=[]
        for h in (base,extra):
            value=(h@x)@(h@y)
            np.testing.assert_allclose(value,np.sum(x*(np.outer(h,h)@y)),atol=1e-16)
            row.append(value)
        sums.append(row)
    return [[0.]+[sums[k+r][1]-sums[k+d][0] for d,r in arms] for k in range(0,12,3)]


def select(stats):
    assert stats.shape==(20,4,7) and np.isfinite(stats).all()
    choice=stats[:10].mean(0).argmax(1)
    taken=stats[:,np.arange(4),choice]
    print("PASS FP64 projector and MLX adjoint; training only, no updates")
    print("0 gate 1 value 2 down; donor->recipient", [arms[i-1] if i else None for i in choice])
    print("selection",taken[:10].mean(0),"confirmation",taken[10:].mean(0))
    gain=taken[10:].sum(1)
    print("confirmation total mean",gain.mean(),"positive pairs",(gain>0).sum(),"of 10")
