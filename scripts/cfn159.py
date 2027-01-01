"""One spectrum-flattening step on each compact R140 FFN update."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn135 import cf,train,shared,compare,Grouped,expand,loss,rate,adam_update


def flatten(d):
    def size(x):
        return mx.sqrt(mx.sum(x*x,axis=(-2,-1),keepdims=True))
    n=size(d)
    x=d/mx.maximum(n,1e-30)
    y=3*x-x@(x.swapaxes(-1,-2)@x)
    return y*(n/mx.maximum(size(y),1e-30))


def adjust(d):
    mats=[]
    for s in "0123":
        mats.extend(mx.split(d["glu"+s],2,-1))
        mats.append(d["down"+s].swapaxes(1,2))
    flat=flatten(mx.stack(mats).reshape(12,96,48)).reshape(4,3,8,12,48)
    out=d.copy()
    for i,s in enumerate("0123"):
        out["glu"+s]=mx.concatenate([flat[i,0],flat[i,1]],-1)
        out["down"+s]=flat[i,2].swapaxes(1,2)
    return out


class Spectral(Grouped):
    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=mx.value_and_grad(lambda w:loss(expand(w,self.multi),x,y))(p)
            d,m,v=adam_update({k:mx.zeros_like(w) for k,w in p.items()},m,v,g,-1.,c1,c2)
            updates=adjust(d)
            return l,{k:w-rate(lr,True)*updates[k] for k,w in p.items()},m,v
        return step


def reference(a):
    mat=a.reshape(96,48)
    u,s,v=np.linalg.svd(mat,full_matrices=False)
    n=np.linalg.norm(s)
    if not n:
        return a
    h=s*(3-(s/n)**2)
    assert np.sum((h/h[0])**2)>=np.sum((s/s[0])**2)-1e-10
    return ((u*(h*n/np.linalg.norm(h)))@v).reshape(a.shape)


def check(mode):
    cf.check(mode,True)
    rng=np.random.default_rng(159)
    fixture=rng.normal(size=(3,96,48)).astype("f")
    fixture[0]=0
    fixture[1,:,0]*=10
    mapped=np.asarray(flatten(mx.array(fixture)))
    np.testing.assert_allclose(mapped,[reference(a.astype(float)) for a in fixture],atol=1e-5,rtol=2e-5)
    assert not mapped[0].any() and np.linalg.norm(mapped[1]-fixture[1])>1
    net=Spectral(mode,True)
    p=net.params.copy()
    for k in ("out","other","gateproj"):
        p[k]=mx.array((.04*rng.normal(size=p[k].shape)).astype("f"))
    x,d,y=cf.fixture()
    ref,g=mx.value_and_grad(lambda w:loss(expand(w,mode),x,y))(p)
    l,new,m,v=net.build(4)(p,net.m,net.v,x,d,y,mx.array(.01),mx.array(.1),mx.array(.001))
    compare(l,ref,2e-5,0)
    for k in p:
        compare(m[k],.1*g[k],1e-6,1e-4)
        compare(v[k],.001*g[k]**2,1e-7,1e-4)
        a=np.asarray((m[k]/.1)/(mx.sqrt(v[k]/.001)+1e-8),float)
        if k.startswith("glu"):
            a=np.concatenate([reference(z) for z in np.split(a,2,-1)],-1)
        elif k.startswith("down"):
            a=reference(a.transpose(0,2,1)).transpose(0,2,1)
        np.testing.assert_allclose(np.asarray(new[k]),np.asarray(p[k])-.0032*a,atol=2e-6,rtol=1e-5)
    print("PASS zero, FP64 SVD, stable rank, Adam moments and all updates",flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mode=cf.partition(data,"r140")
    train(data,out,lambda:Spectral(mode,True),lambda:check(mode),48000,
          lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=shared)
    (out/"head.bits").write_bytes(mode)
