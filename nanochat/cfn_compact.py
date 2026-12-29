"""R105: train the factors, expand into the exact untied R104 predictor."""
import mlx.core as mx
import numpy as np
from .cfn_wide import loss,adam_update

# width, FFN, embedding rank, lag rank (0 = DCT), gate rank, budget
configs={
    "a":(96,128,48,16,8,320000),
    "b":(80,104,48,16,8,240000),
    "c":(64,96,40,16,8,180000),
    "d":(48,92,32,8,4,122775),
    "e":(48,64,32,8,4,106432),
    "s":(48,92,32,0,4,122775),
}


def initial(arm):
    d,h,r,l,g,_=configs[arm]
    rng=np.random.default_rng(105)
    def w(i,j,s=1.):
        return mx.array(rng.normal(0,s/i**.5,(i,j)).astype("f"))
    p=dict(E=w(1024,r,3.2),Eproj=w(r,d),out=mx.zeros((d,d)),other=mx.zeros((d,d)),
           route=w(d,2,.2),gate=w(16,g),gateproj=mx.zeros((g,1024)),near=w(5,d,.25))
    for s in "0123":
        p["glu"+s]=w(d,2*h)
        p["down"+s]=w(h,d,.28)
        if s!="0":
            p["src"+s]=w(d,64+d,.65)
            p["read"+s]=w(d,d,.22)
            p["clock"+s]=mx.linspace(-4.,1.,16)
    for s in "0123":
        if l:
            p["lag"+s]=w(d,l,.35)
            p["lagproj"+s]=w(l,d)
        else:
            p["diag"+s]=mx.array(rng.choice([-.705,.705],(3,d)).astype("f"))
    return p


def dct(d):
    i=np.arange(d)
    h=np.cos(np.pi*i[:,None]*(i+.5)/d)*(2/d)**.5
    h[0]*=2**-.5
    return mx.array(h.astype("f"))


def expand(p):
    z=dict(p)
    for k in ("E","gate"):
        z[k]=p[k]@z.pop(k+"proj")
    if "diag0" in p:
        h=dct(p["out"].shape[0])
        for s in "0123":
            a,b,c=z.pop("diag"+s)
            z["lag"+s]=((a[:,None]*h*b)@h)*c
    else:
        for s in "0123":
            z["lag"+s]=p["lag"+s]@z.pop("lagproj"+s)
    return z


def objective(p,x,y):
    return loss(expand(p),x,y)


class Compact:
    def __init__(self,arm):
        self.params=initial(arm)
        self.m={k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v=self.m.copy()

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            value,grad=mx.value_and_grad(objective)(p,x,y)
            return value,*adam_update(p,m,v,grad,.28*lr,c1,c2)
        return step
