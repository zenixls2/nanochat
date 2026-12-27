"""R79: independent latent draw at each token, one tied vocab projection."""
import mlx.core as mx
import numpy as np
from .srn_backprop import CompiledAdam
from .srn_repr import VECTOR, initialize, compact, rms


def init(net,k,seed):
    assert k in (2,4,8)
    p = initialize(net,VECTOR+"W")
    width = min(336,(123000-120928-1056*k)//192+336)
    for s in ("","2"):
        a,b = mx.split(p["glu"+s],2,-1)
        p["glu"+s] = mx.concatenate([a[:,:width],b[:,:width]],-1)
        p["down"+s] = p["down"+s][:width]
    p["tilt"] = mx.zeros((1024,k))
    rng = np.random.default_rng(seed)
    p["route"] = mx.array(rng.normal(0,.06,(32,k)).astype("float32"))
    return p


def logits(p,x,d):
    h = rms(compact(p,p["E"][x],[None]*min(2,d),VECTOR+"W"))
    return p["gate"][x%16]+(h@p["out"])@p["E"].T, h@p["route"]


def factors(p,x,d):
    l,w = logits(p,x,d)
    b = mx.softmax(l,-1)
    c = mx.exp(p["tilt"]-p["tilt"].max(0))
    return b,c,mx.softmax(w,-1)/(b@c)


def predict(p,x,d=16):
    b,c,u = factors(p,x,d)
    return b*(u@c.T)


def nll(p,x,f,y,d):
    b,c,u = factors(p,x,d)
    obs = mx.take_along_axis(b,y[...,None],axis=-1)[...,0]
    return -(mx.log(obs)+mx.log((c[y]*u).sum(-1))).mean()


class TiltAdam(CompiledAdam):
    def __init__(self,net,k,seed):
        self.params = init(net,k,seed)
        self.m = {k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v = self.m.copy()
        self.graphs = {}
        self.grad = mx.value_and_grad(nll)

    def step(self,batch,depth,i):
        return super().step(batch,min(2,depth),i)
