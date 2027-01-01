"""One output-space correction before compact Adam, first FFN only."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn135 import cf,train,shared,compare,Grouped,expand,loss,rate,adam_update
from nanochat.cfn_walsh_metal import mapping

P=mapping(48,12,0,"plain")


def pull(a):
    return mx.grad(lambda w:(P(w)*a).sum())(mx.zeros((8,48,12)))


def correction(h,d):
    g=h.T@d
    e=g-P(pull(g))
    r=pull(h.T@(h@e))
    z=h@P(r)
    den=(z*z).sum()
    return r*((r*r).sum()/mx.where(den>0,den,1.))*(den>0)


def adjusted(p,x,y,mode):
    def objective(w,delta):
        trace=[]
        l=loss(expand(w,mode),x,y,local_delta=delta,hidden_trace=trace)
        return l,mx.stop_gradient(trace[0])
    (l,h),(g,d)=mx.value_and_grad(objective,argnums=(0,1))(p,mx.zeros((*x.T.shape,96)))
    g["down0"]=g["down0"]+correction(h.reshape(-1,384),d.reshape(-1,96))
    return l,g


class Transfer(Grouped):
    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=adjusted(p,x,y,self.multi)
            return l,*adam_update(p,m,v,g,rate(lr,True),c1,c2)
        return step


def check(mode):
    cf.check(mode,True)
    net=Transfer(mode,True)
    p=net.params.copy()
    mx.random.seed(185)
    for k in ("out","other","gateproj"):
        p[k]=.04*mx.random.normal(p[k].shape)
    x,ds,y=cf.fixture()
    ref,g=mx.value_and_grad(lambda w:loss(expand(w,mode),x,y))(p)
    trace=[]
    z=expand(p,mode)
    loss(z,x,y,hidden_trace=trace)
    h=np.asarray(trace[0],float).reshape(-1,384)
    dense=np.asarray(mx.grad(lambda w:loss(dict(z,down0=w),x,y))(z["down0"]),float)
    def project(mat):
        a=np.zeros((8,48,12))
        for i in range(8):
            for j in range(8):
                a[(j-i)%8]+=(-1)**((i&j).bit_count())*mat[48*i:48*i+48,12*j:12*j+12]/np.sqrt(8)
        full=np.block([[(-1)**((i&j).bit_count())*a[(j-i)%8]/np.sqrt(8)
                        for j in range(8)] for i in range(8)])
        return a,full
    error=h@(dense-project(dense)[1])
    r,pr=project(h.T@error)
    direction=h@pr
    alpha=(direction*error).sum()/(direction**2).sum()
    assert np.linalg.norm(error-alpha*direction)<np.linalg.norm(error)
    assert not mx.any(correction(mx.ones((4,384)),mx.zeros((4,96)))).item()
    value,_,m,_=net.build(4)(p,net.m,net.v,x,ds,y,mx.array(.01),mx.array(.1),mx.array(.001))
    compare(value,ref,2e-5,0)
    for k in p:
        expected=np.asarray(g[k],float)+(alpha*r if k=="down0" else 0.)
        np.testing.assert_allclose(np.asarray(m[k])*10,expected,atol=8e-6,rtol=.003)
    assert np.linalg.norm(np.asarray(m["down0"])*10-np.asarray(g["down0"]))>1e-6
    print("PASS FP64 output correction, unchanged loss and other gradients, zero guard",flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mode=cf.partition(data,"r161")
    train(data,out,lambda:Transfer(mode,True),lambda:check(mode),48000,
          lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=shared)
    (out/"head.bits").write_bytes(mode)
