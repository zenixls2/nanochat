"""Balanced group noise on R161; deterministic across process boundaries."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn135 import cf,train,shared,compare,Grouped,expand,loss,rate,adam_update


def signs():
    a=-np.ones((70,8),dtype="f")
    for i,subset in enumerate(combinations(range(8),4)):
        a[i,list(subset)]=1
    return a


def noisy(p,mode,gain):
    z=expand(p,mode)
    for i in range(4):
        k=f"down{i}"
        z[k]=(z[k].reshape(8,48,96)*gain[i,:,None,None]).reshape(384,96)
    return z


class Balanced(Grouped):
    def __init__(self,mode):
        super().__init__(mode,True)
        self.m["iteration"]=mx.array(0.,mx.float32)

    def build(self,depth):
        streams=np.random.SeedSequence(186).spawn(4)
        ids=mx.array(np.stack([np.random.default_rng(s).integers(70,size=48000,dtype="i")
                               for s in streams],1))
        patterns=mx.array(signs())
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            t=m["iteration"]
            gain=1+patterns[ids[t.astype(mx.int32)]]*mx.minimum(1.,(47999-t)/8000)/8
            l,g=mx.value_and_grad(lambda w:loss(noisy(w,self.multi,gain),x,y))(p)
            new,first,second=adam_update(p,m,v,g,rate(lr,True),c1,c2)
            first["iteration"]=t+1
            return l,new,first,second
        return step


def check(mode):
    cf.check(mode,True)
    s=signs().astype(float)
    assert not s.sum(1).any() and not s.sum(0).any()
    a=np.random.default_rng(186).normal(size=(8,96))
    np.testing.assert_allclose(((s@a/8)**2).sum(1).mean(),((a-a.mean(0))**2).sum()/56)
    net=Balanced(mode)
    p=net.params.copy()
    mx.random.seed(186)
    for k in ("out","other","gateproj"):
        p[k]=.04*mx.random.normal(p[k].shape)
    x,d,y=cf.fixture()
    step=net.build(4)
    for t in (0,8192,43999,47999):
        m=dict(net.m,iteration=mx.array(float(t)))
        l,_,first,_=step(p,m,net.v,x,d,y,mx.array(.01),mx.array(.1),mx.array(.001))
        assert first["iteration"].item()==t+1
        idx=[np.random.default_rng(r).integers(70,size=t+1,dtype="i")[-1]
             for r in np.random.SeedSequence(186).spawn(4)]
        def reference(w):
            z=expand(w,mode)
            if t<47999:
                for i,j in enumerate(idx):
                    u,b=mx.split(z[f"glu{i}"],2,-1)
                    weights=mx.array(np.repeat(1+s[j]*min(1,(47999-t)/8000)/8,48).astype("f"))
                    z[f"glu{i}"]=mx.concatenate([u,b*weights],-1)
            return loss(z,x,y)
        ref,g=mx.value_and_grad(reference)(p)
        compare(l,ref,2e-5,0)
        for k in p:
            compare(first[k]*10,g[k],8e-6,.003)
    print("PASS balanced variance, indexed draws, value-side gradients and clean endpoint",flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mode=cf.partition(data,"r161")
    train(data,out,lambda:Balanced(mode),lambda:check(mode),48000,
          lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=shared)
    (out/"head.bits").write_bytes(mode)
