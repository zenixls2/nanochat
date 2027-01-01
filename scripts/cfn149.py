"""R140 with agreement-weighted Adam directions on the FFN only."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn135 import cf,train,shared,compare,Grouped,expand,loss,rate,adam_update,pull


def ffn(k):
    return k.startswith(("glu","down"))


def gradients(p,mode,x,y):
    value,dense=mx.value_and_grad(loss)(expand(p,mode),x,y)
    g=pull(p,mode,dense)
    # The derivative of |W 1| is |W| for a signed one-sparse row map W.
    ones={k:mx.ones_like(v) if ffn(k) else v for k,v in p.items()}
    def absolute(w):
        z=expand(w,mode)
        return sum((mx.abs(z[k])*mx.abs(v)).sum() for k,v in dense.items() if ffn(k))
    total=mx.grad(absolute)(ones)
    return value,g,{k:total[k] for k in p if ffn(k)}


def adjust(d,g,total):
    c=mx.minimum(1.,mx.abs(g)/mx.maximum(total,1e-30))
    weighted=d*(1+c)*.5
    return weighted*mx.sqrt((d*d).sum()/mx.maximum((weighted*weighted).sum(),1e-30))


class Agreement(Grouped):
    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            value,g,total=gradients(p,self.multi,x,y)
            d,m,v=adam_update({k:mx.zeros_like(a) for k,a in p.items()},m,v,g,-1.,c1,c2)
            new={k:a-rate(lr,True)*(adjust(d[k],g[k],total[k]) if ffn(k) else d[k])
                 for k,a in p.items()}
            return value,new,m,v
        return step


def check(mode):
    cf.check(mode,True)
    net=Agreement(mode,True)
    p=net.params.copy()
    mx.random.seed(149)
    for k in ("out","other","gateproj"):
        p[k]=.04*mx.random.normal(p[k].shape)
    x,d,y=cf.fixture()
    value,g,total=gradients(p,mode,x,y)
    ref,true=mx.value_and_grad(lambda w:loss(expand(w,mode),x,y))(p)
    compare(value,ref,2e-5,0)
    dense=mx.grad(loss)(expand(p,mode),x,y)
    l,new,m,v=net.build(4)(p,net.m,net.v,x,d,y,mx.array(.01),mx.array(.1),mx.array(.001))
    compare(l,ref,2e-5,0)
    for k in p:
        compare(g[k],true[k],1e-6,1e-4)
        compare(m[k],.1*g[k],1e-6,1e-4)
        compare(v[k],.001*g[k]**2,1e-7,1e-4)
        direction=(m[k]/.1)/(mx.sqrt(v[k]/.001)+1e-8)
        if not ffn(k):
            compare(new[k],p[k]-.0032*direction,2e-6,1e-5)
            continue
        a=np.asarray(dense[k],float)
        if k.startswith("glu"):
            for _ in range(int(k[-1])):
                a=a.reshape(12,8,-1).swapaxes(0,1).reshape(96,-1)
            a=a.reshape(96,2,8,48).swapaxes(1,2).reshape(96,768)
        _,i,j=p[k].shape
        blocks=a.reshape(8,i,8,j)
        pieces=np.array([[blocks[r,:,(r+s)%8,:]*(-1)**((r&((r+s)%8)).bit_count())
                          for s in range(8)] for r in range(8)])/np.sqrt(8)
        denominator=np.abs(pieces).sum(0)
        np.testing.assert_allclose(denominator,np.asarray(total[k]),atol=1e-7,rtol=1e-5)
        np.testing.assert_allclose(pieces.sum(0),np.asarray(g[k]),atol=1e-7,rtol=1e-5)
        delta=(np.asarray(p[k],float)-np.asarray(new[k],float))/.0032
        raw=np.asarray(direction,float)
        weighted=raw*(1+np.abs(pieces.sum(0))/np.maximum(denominator,1e-30))
        expected=weighted*np.linalg.norm(raw)/np.linalg.norm(weighted)
        assert np.linalg.norm(delta-expected)<.002*np.linalg.norm(raw)
        assert np.linalg.norm(delta-raw)>.01*np.linalg.norm(raw)
        np.testing.assert_allclose(np.linalg.norm(delta),np.linalg.norm(raw),rtol=1e-5)
    print("PASS eight signed and absolute pulls, Adam moments, directions and norms",flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mode=cf.partition(data,"r140")
    train(data,out,lambda:Agreement(mode,True),lambda:check(mode),48000,
          lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=shared)
    (out/"head.bits").write_bytes(mode)
