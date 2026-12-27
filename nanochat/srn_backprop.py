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


def prefix_kernel(q,key,v,s):
    H = mx.cumsum(key[...,None]*v[...,None,:],0)/mx.cumsum(key,0)[...,None]
    raw = (.875*mx.eye(16)+.125*(q@H))*s[...,None,:]
    return raw/raw.sum(-1,keepdims=True)


def apply_read(p,x):
    if isinstance(p,tuple):
        q,H,s,den = p
        y = s*x
        return (7*y+q@(H@y))/den
    return p@x


def read_kernels(w,x,depth,static,fast,factored=False):
    if not depth:
        return []
    Q,K,V = w["query"],w["key"],w["value"]
    s = w["accept"][x]
    prev = mx.concatenate([x[:1],x[:-1]])
    if static:
        # R59: one causal read per prefix, shared across all inner steps.
        return [prefix_kernel(Q,K.T[prev],V[x],s)]*depth
    h = mx.zeros((*x.shape,16,32))
    gain = (mx.arange(8)+.5)/8+.5
    kernels = []
    if fast:
        logq,basekey,logv = mx.log(Q),K.T[prev],mx.log(V[x])
        # Project all 32 coordinates in one pass. The first four columns
        # give unweighted bank sums; the last four also apply the bank gain.
        repeat = mx.tile(mx.eye(4),(8,1))
        expand = (repeat.reshape(8,4,4)*gain[:,None,None]).reshape(32,4)
        project = mx.concatenate([repeat,expand],axis=1)/8
        accept_drive = 4*(s-.5)[...,None]
    for l in range(depth):
        if fast and l==0:
            q,key,v = mx.softmax(logq,axis=-1),basekey,mx.softmax(logv,axis=-1)
        elif fast:
            pooled = h@project
            offsets = pooled[...,:4]
            q = mx.softmax(logq+offsets,axis=-1)
            key = basekey*mx.exp(pooled[...,4:].mean(-2))
            v = mx.softmax(logv+offsets.mean(-1),axis=-1)
        else:
            logq,basekey,logv = mx.log(Q),K.T[prev],mx.log(V[x])
            groups = h.reshape(*x.shape,16,8,4)
            q = mx.softmax(logq+groups.mean(-2),axis=-1)
            key = basekey*mx.exp((groups*gain[:,None]).mean(-2).mean(-2))
            v = mx.softmax(logv+h.mean(-1),axis=-1)
        if factored:
            H = mx.cumsum(key[...,None]*v[...,None,:],0)/mx.cumsum(key,0)[...,None]
            col = s[...,None]
            p = q,H,col,7*col+q@(H@col)
        else:
            p = prefix_kernel(q,key,v,s)
        kernels.append(p)
        if l+1<depth:
            drive = (accept_drive if fast else 4*(s-.5)[...,None])*(1+4*q)
            impulse = drive@expand.T if fast else (drive[...,None,:]*gain[:,None]).reshape(h.shape)
            h = mx.tanh(impulse if fast and l==0 else .5*h+.5*apply_read(p,h)+impulse)
    return kernels


def transport(kernels,u,depth,mode):
    if mode=="tree":
        while len(kernels)>1:
            kernels = [a@b for a,b in zip(kernels[::2],kernels[1::2])] + (
                kernels[-1:] if len(kernels)%2 else [])
    if mode in ("cap","repeat") and depth>2:
        if mode=="repeat":
            kernels = kernels[:1]+kernels[1:]*(depth-1)
        else:
            p = kernels[-1]
            n = depth-1
            while n:
                if n&1:
                    u = (p@u[...,None]).squeeze(-1)
                n >>= 1
                if n:
                    p = p@p
            kernels = kernels[:1]
    for p in reversed(kernels):
        u = apply_read(p,u[...,None]).squeeze(-1)
    return u


def loss(params,x,features,y,depth,*,static=False,fast=False,mode="full"):
    w = weights(params)
    refresh = min(depth,2) if mode in ("cap","repeat") else depth
    kernels = read_kernels(w,x,refresh,static,fast,mode=="factored")
    gate = mx.exp(features@mx.log(w["gate"]))
    z = gate@w["b"].T
    u = w["b"].T[y]/z
    u = transport(kernels,u,depth,mode)
    A = (w["t"][:,:,None,:]*w["s"].transpose(1,2,0)[:,None]).reshape(80,80)
    prior = w["pi"]
    scales = []
    if fast:
        u = mx.tile(u,(1,1,5))
    for t in range(len(x)):
        post = prior*(u[t] if fast else mx.tile(u[t],(1,5)))
        scale = post.sum(-1,keepdims=True)
        scales.append(scale)
        if t+1<len(x):
            prior = (post/scale)@A
    observed = mx.take_along_axis(gate,y[...,None],axis=-1)
    return -mx.mean(mx.log(mx.stack(scales))+mx.log(observed))


def schedule(i):
    return min(1.,i/512)*(.0055+.0045*math.cos(math.pi*max(0,i-512)/(48397-512)))


def adam_update(params,m,v,g,lr,c1,c2):
    new,first,second = {},{},{}
    for k in params:
        first[k] = .9*m[k]+.1*g[k]
        second[k] = .999*v[k]+.001*mx.square(g[k])
        delta = first[k]/c1/(mx.sqrt(second[k]/c2)+1e-8)
        new[k] = params[k]-lr*delta
    return new,first,second


class Adam:
    def __init__(self,net,static=False):
        self.params = init(net)
        self.m = {k:mx.zeros_like(p) for k,p in self.params.items()}
        self.v = self.m.copy()
        self.grad = mx.value_and_grad(lambda params,x,f,y,d: loss(params,x,f,y,d,static=static))

    def step(self,batch,depth,i):
        nll,g = self.grad(self.params,*batch,depth)
        self.params,self.m,self.v = adam_update(
            self.params,self.m,self.v,g,schedule(i),1-.9**i,1-.999**i)
        return self.finish(nll,i)

    def finish(self,nll,i):
        mx.eval(nll,self.params,self.m,self.v)
        value = nll.item()
        if not math.isfinite(value):
            raise ArithmeticError(i)
        return value


def packed_inputs(net,y):
    """Time-major arrays. Same FP32 parity recurrence as Conditional."""
    ids = np.ascontiguousarray(y.numpy().T,dtype=np.int32)
    x = np.empty_like(ids)
    x[0],x[1:] = net.bos,ids[:-1]
    f = np.zeros((*ids.shape,66),dtype=np.float32)
    flat = f.reshape(-1,66)
    t = np.arange(ids.size)
    flat[t,x.ravel()//32] = 1
    flat[t,32+x.ravel()%32] = 1
    r = np.zeros(len(x[0]),dtype=np.float32)
    for i,bit in enumerate((x%2).astype(np.float32)):
        r = (r+bit)*.5
        f[i,:,64],f[i,:,65] = 1-r,r
    return mx.array(x),mx.array(f),mx.array(ids)


class CompiledAdam(Adam):
    """Depth-keyed graphs; parameters, moments and schedule are explicit inputs."""
    def __init__(self,net,mode="full"):
        super().__init__(net)
        self.graphs = {}
        assert mode in ("full","tree","cap","repeat","factored")
        self.grad = mx.value_and_grad(lambda p,x,f,y,d: loss(p,x,f,y,d,fast=True,mode=mode))

    def build(self,depth):
        grad = self.grad
        def update(params,m,v,x,f,y,lr,c1,c2):
            nll,g = grad(params,x,f,y,depth)
            return nll,*adam_update(params,m,v,g,lr,c1,c2)
        return mx.compile(update)

    def step(self,batch,depth,i):
        if depth not in self.graphs:
            self.graphs[depth] = self.build(depth)
        nll,self.params,self.m,self.v = self.graphs[depth](
            self.params,self.m,self.v,*batch,mx.array(schedule(i)),
            mx.array(1-.9**i),mx.array(1-.999**i))
        return self.finish(nll,i)
