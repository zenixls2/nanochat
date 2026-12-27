"""MLX full BPTT for R72-W. Export uses the original Vector state dict."""
import math
import mlx.core as mx
import numpy as np
import torch


ROWS = ("pi","t","s","b","query","key","value")


def init(net):
    params = {name:mx.log(mx.array(getattr(net,name).numpy())) for name in (*ROWS,"gate")}
    a = mx.array(net.accept.numpy())
    params["accept"] = mx.log((a-.1)/(.9-a))
    return params


def weights(params):
    w = {k:mx.softmax(params[k],axis=-1) for k in ROWS}
    w["accept"] = .1+.8*mx.sigmoid(params["accept"])
    g = params["gate"]
    w["gate"] = mx.exp(g-g.max(-1,keepdims=True))
    return w


def export(net,params):
    for name,row in weights(params).items():
        value = torch.from_numpy(np.array(row,copy=True))
        if not torch.isfinite(value).all() or value.min()<=0:
            raise ArithmeticError(name)
        getattr(net,name).copy_(value)


def inputs(net,y):
    x = y.roll(1,1)
    x[:,0] = net.bos
    return (mx.array(x.T.contiguous().int().numpy()),
            mx.array(net.features(x).transpose(0,1).contiguous().numpy()),
            mx.array(y.T.contiguous().int().numpy()))


def loss(params,x,features,y,depth,*,static=False):
    w = weights(params)
    Q,K,V = w["query"],w["key"],w["value"]
    s = w["accept"][x]
    prev = mx.concatenate([x[:1],x[:-1]])
    if not static:
        h = mx.zeros((*x.shape,16,32))
        gain = (mx.arange(8)+.5)/8+.5
    kernels = []
    if static and depth:
        # R59: one causal read per prefix, shared across all inner steps.
        key = K.T[prev]
        H = mx.cumsum(key[...,None]*V[x][...,None,:],0)/mx.cumsum(key,0)[...,None]
        raw = (.875*mx.eye(16)+.125*(Q@H))*s[...,None,:]
        kernels = [raw/raw.sum(-1,keepdims=True)]*depth
    for l in range(0 if static else depth):
        groups = h.reshape(*x.shape,16,8,4)
        q = mx.softmax(mx.log(Q)+groups.mean(-2),axis=-1)
        key = K.T[prev]*mx.exp((groups*gain[:,None]).mean(-2).mean(-2))
        v = mx.softmax(mx.log(V[x])+h.mean(-1),axis=-1)
        H = mx.cumsum(key[...,None]*v[...,None,:],0)/mx.cumsum(key,0)[...,None]
        raw = (.875*mx.eye(16)+.125*(q@H))*s[...,None,:]
        p = raw/raw.sum(-1,keepdims=True)
        kernels.append(p)
        if l+1<depth:
            drive = 4*(s-.5)[...,None]*(1+4*q)
            h = mx.tanh(.5*h+.5*(p@h)+(drive[...,None,:]*gain[:,None]).reshape(h.shape))
    gate = mx.exp(features@mx.log(w["gate"]))
    z = gate@w["b"].T
    u = w["b"].T[y]/z
    for p in reversed(kernels):
        u = (p@u[...,None]).squeeze(-1)
    A = (w["t"][:,:,None,:]*w["s"].transpose(1,2,0)[:,None]).reshape(80,80)
    prior = w["pi"]
    scales = []
    for t in range(len(x)):
        post = prior*mx.tile(u[t],(1,5))
        scale = post.sum(-1,keepdims=True)
        scales.append(scale)
        prior = (post/scale)@A
    observed = mx.take_along_axis(gate,y[...,None],axis=-1)
    return -mx.mean(mx.log(mx.stack(scales))+mx.log(observed))


class Adam:
    def __init__(self,net,static=False):
        self.params = init(net)
        self.m = {k:mx.zeros_like(p) for k,p in self.params.items()}
        self.v = self.m.copy()
        self.grad = mx.value_and_grad(lambda params,x,f,y,d: loss(params,x,f,y,d,static=static))

    def step(self,batch,depth,i):
        nll,g = self.grad(self.params,*batch,depth)
        lr = min(1.,i/512)*(.0055+.0045*math.cos(math.pi*max(0,i-512)/(48397-512)))
        for k in self.params:
            self.m[k] = .9*self.m[k]+.1*g[k]
            self.v[k] = .999*self.v[k]+.001*mx.square(g[k])
            delta = self.m[k]/(1-.9**i)/(mx.sqrt(self.v[k]/(1-.999**i))+1e-8)
            self.params[k] = self.params[k]-lr*delta
        mx.eval(nll,self.params,self.m,self.v)
        if not math.isfinite(nll.item()):
            raise ArithmeticError(i)
        return nll.item()
