"""Train R161 in fixed initial down-Gram coordinates; store folded weights."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn135 import cf,train,shared,compare,Grouped,expand,loss,rate,adam_update
from scripts.cfn178 import dense,digest


def factors(data,mode):
    path=data/"r93control/train.u16"
    assert digest(path)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    x=np.fromfile(path,"<u2",2048).reshape(32,64).astype("i")
    x[:,1:]=x[:,:-1].copy()
    x[:,0]=1015
    p=cf.initial(mode)
    z=expand(p,mode)
    inputs=[]
    cf.oracle(p,x,mode,inputs=inputs)
    factors={}
    for i,s in enumerate("0123"):
        gate,value=np.split(inputs[i].reshape(-1,96)@np.asarray(z["glu"+s]),2,1)
        h=gate*value/(1+np.exp(-gate))
        gram=np.zeros((384,384))
        w=np.asarray(p["down"+s]).reshape(384,12)
        np.testing.assert_allclose(dense(w),np.asarray(z["down"+s]),atol=1e-7)
        blocks=np.split(h,8,1)
        for c in range(8):
            design=np.concatenate([(-1)**(((c-j)%8&c).bit_count())*blocks[(c-j)%8]
                                   for j in range(8)],1)/np.sqrt(8)
            gram+=design.T@design/len(h)
            np.testing.assert_allclose(design@w,h@dense(w)[:,12*c:12*c+12],atol=1e-9)
        gram/=np.trace(gram)/384
        L=np.linalg.cholesky(gram+.1*np.eye(384))
        f=np.linalg.inv(L.T)
        eig=np.linalg.eigvalsh(gram)
        spec=np.linalg.eigvalsh(f.T@gram@f)
        np.testing.assert_allclose(spec,eig/(eig+.1),atol=1e-10)
        print("down",s,"initial participation before/after",*[a.sum()**2/(a@a) for a in (eig,spec)],flush=True)
        factors["down"+s]=mx.array(f.astype("f"))
    return factors


class Folded(Grouped):
    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=mx.value_and_grad(lambda w:loss(expand(w,self.multi),x,y))(p)
            for k,f in self.maps.items():
                g[k]=(f.T@g[k].reshape(384,12)).reshape(8,48,12)
            d,m,v=adam_update({k:mx.zeros_like(w) for k,w in p.items()},m,v,g,-1.,c1,c2)
            for k,f in self.maps.items():
                d[k]=(f@d[k].reshape(384,12)).reshape(8,48,12)
            return l,{k:w-rate(lr,True)*d[k] for k,w in p.items()},m,v
        return step


def main(data,out):
    mode=cf.partition(data,"r161")
    maps=factors(data,mode)
    def factory():
        net=Folded(mode,True)
        net.maps=maps
        return net
    def check():
        cf.check(mode,True)
        net=factory()
        p=net.params.copy()
        rng=np.random.default_rng(190)
        for k in ("out","other","gateproj"):
            p[k]=mx.array((.04*rng.normal(size=p[k].shape)).astype("f"))
        x,d,y=cf.fixture()
        ref,g=mx.value_and_grad(lambda w:loss(expand(w,mode),x,y))(p)
        l,new,m,v=net.build(4)(p,net.m,net.v,x,d,y,mx.array(.01),mx.array(.1),mx.array(.001))
        compare(l,ref,2e-5,0)
        for k in p:
            expected=g[k] if k not in maps else (maps[k].T@g[k].reshape(384,12)).reshape(8,48,12)
            compare(m[k],.1*expected,1e-6,1e-4)
            compare(v[k],.001*expected**2,1e-7,1e-4)
            a=np.asarray((m[k]/.1)/(mx.sqrt(v[k]/.001)+1e-8),float)
            w=np.asarray(p[k],float)
            if k in maps:
                f=np.asarray(maps[k],float)
                theta=np.linalg.solve(f,w.reshape(384,12))
                result=(f@(theta-.0032*a.reshape(384,12))).reshape(w.shape)
            else:
                result=w-.0032*a
            np.testing.assert_allclose(np.asarray(new[k]),result,atol=2e-6,rtol=1e-5)
        print("PASS fixed training Gram, coordinate Adam and FP64 fold",flush=True)
    train(data,out,factory,check,48000,lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=shared)
    (out/"head.bits").write_bytes(mode)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
