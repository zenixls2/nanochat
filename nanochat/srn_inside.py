"""R80: two internal sites with exact marginalization over four layer paths."""
import mlx.core as mx
import numpy as np
from .srn_hybrid import init
from .srn_mix_fast import FastAdam, _observed
from .srn_repr import VECTOR, compact, rms, retrieve

ARMS = ("A","E","C","AEC")


def initialize(net,arm,seed):
    assert arm in ARMS
    p = init(net,"mix")
    rng = np.random.default_rng(seed)
    def matrix(*shape):
        return mx.array(rng.normal(0,.06,shape).astype("float32"))
    if seed!=75:
        # Vary representation and routing, retaining zero initial projection.
        p["E"] = matrix(1024,32)*(6/(.06*32**.5))
        p["route"] = matrix(32,1)
    if "A" in arm:
        p["up"] = matrix(32,8)
        p["back"] = matrix(2,4,32)
    if "C" in arm:
        p["prior"] = matrix(32,2)
        p["evidence"] = matrix(2,32)
        p["move"] = matrix(2,32)
    if "E" in arm:
        p["short"] = mx.zeros((12,))
    return p


def paths(p,x,d):
    h = compact(p,p["E"][x],[None]*min(d,1),VECTOR+"W")
    h1 = rms(h)
    if "up" in p:
        a = mx.tanh(h1@p["up"]).reshape(*x.shape,2,4)
        delta = (a[...,None,:]@p["back"])[...,0,:]
    else:
        delta = mx.zeros((2,32))
    sites = h1[...,None,:]+delta
    h2 = h
    change = 0
    if d>=2:
        read = retrieve(p,h,h[...,None,:],"2")
        v = h+h1+read
        a,b = mx.split(rms(v)@p["glu2"],2,-1)
        h2 = v+(a*mx.sigmoid(a)*b)@p["down2"]
        if "short" in p:
            short = retrieve(dict(p,position2=p["short"]),h,h[...,None,:],"2")
            change = mx.stack([short-read,mx.zeros_like(read)],-2)
    out = rms(h2[...,None,:]+delta+change)
    t = rms(h2)@p["route"]
    if "move" in p:
        log_e = -mx.logaddexp(0.,-(sites*p["evidence"]).sum(-1))
        post = mx.softmax(h1@p["prior"]+log_e,-1)
        t = t+(sites*p["move"]).sum(-1)
    else:
        post = mx.full((*x.shape,2),.5)
    a = mx.broadcast_to(mx.sigmoid(t),post.shape)
    joint = post[...,None]*mx.stack([a,1-a],-1)
    u = mx.stack([out[...,0,:]@p["out"],out[...,1,:]@p["other"]],-2)
    return joint,u@p["E"].T+p["gate"][x%16][...,None,:]


def predict(p,x,d=16):
    joint,z = paths(p,x,d)
    return (joint.sum(-2)[...,None]*mx.softmax(z,-1)).sum(-2)


def loss(p,x,f,y,d):
    joint,z = paths(p,x,d)
    logs = _observed(z,y)[0]
    offset = logs.max(-1,keepdims=True)
    return -(mx.log((joint.sum(-2)*mx.exp(logs-offset)).sum(-1))+offset[...,0]).mean()


class InsideAdam(FastAdam):
    def __init__(self,net,arm,seed):
        self.params = initialize(net,arm,seed)
        self.m = {k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v = self.m.copy()
        self.graphs = {}
        self.grad = mx.value_and_grad(loss)
