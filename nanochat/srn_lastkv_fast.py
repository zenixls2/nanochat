"""R82 MLX: train the serial prefix, batch the final read. Time-major IDs."""
import mlx.core as mx
from .srn_lastkv import LoopAdam
from .srn_mix_fast import _observed


def norm(x):
    return mx.fast.rms_norm(x,None,1e-5)


def reads(q,kv,lag,pos,short=None):
    k,v = kv[...,:8],kv[...,8:]
    dot = (q@k.transpose(0,2,1))*(8**-.5)
    remote = None
    if short is not None or k.shape[1]>len(pos):
        remote = mx.sigmoid(q)@mx.sigmoid(k).transpose(0,2,1)

    def weights(bias):
        z = dot+bias[mx.clip(lag,0,len(bias)-1)]
        w = mx.softmax(mx.where((lag>=0)&(lag<len(bias)),z,-float("inf")),-1)
        if k.shape[1]>len(bias):
            r = remote*(lag>=len(bias))
            w = w+r/(r.sum(-1,keepdims=True)+1e-6)
        return w
    w = weights(pos)
    if short is not None:
        w = mx.concatenate([w,weights(short)],1)
    return w@v


def update(p,s,h,z,att,i):
    a = h+z+att
    gate,b = mx.split(norm(a)@p["glu"+s],2,-1)
    after = a+((gate*mx.sigmoid(gate))*b)@p["down"+s]
    if "step" in p and i>=3:
        # A tied, bounded correction for all late iterations.
        return h+mx.sigmoid(p["step"])*(after-h)
    return after


def head(p,x,rounds,size=16):
    assert rounds>=1 and size>0
    e = p["E"][x.T]
    stem = e+mx.concatenate([e[:,:1],e[:,:-1]],1)@p["lag"]
    zs = norm(stem)
    qs = zs@p["memory"]
    g = mx.sigmoid(p["blend"])
    t = mx.arange(len(x))
    lag = t[:,None]-t[None,:]
    prev,deep,inputs,normalized,projections = [],[],[],[],[]
    for start in range(0,len(x),size):
        sl = slice(start,start+size)
        h = stem[:,sl]
        local = []
        mask = lag[sl,:start+size]
        for i in range(rounds):
            s = "2" if i else ""
            z = norm(h) if i else zs[:,sl]
            full = z@p["memory2"] if i else qs[:,sl]
            here = full[...,8:]
            local.append(here)
            if prev:
                near = prev[i]+g[min(i,1)]*(deep[-1]-prev[i])
                kv = mx.concatenate(deep[:-1]+[near,here],1)
            else:
                kv = here
            att = reads(full[...,:8],kv,mask,p["position"+s])@p["read"+s]
            h = update(p,s,h,z,att,i)
        prev = local
        inputs.append(h)
        z = norm(h)
        normalized.append(z)
        proj = z@p["memory2"]
        projections.append(proj)
        deep.append(proj[...,8:])
    full = mx.concatenate(projections,1)
    pair = reads(full[...,:8],full[...,8:],lag,p["position2"],p["short"])@p["read2"]
    long,short = mx.split(pair,2,1)
    h = update(p,"2",mx.concatenate(inputs,1),mx.concatenate(normalized,1),long,rounds)
    u = norm(h)
    r = mx.sigmoid(u@p["route"])
    reps = mx.stack([norm(h+(short-long))@p["out"],u@p["other"]],2)
    logits = reps@p["E"].T+p["gate"][x.T%16][...,None,:]
    return mx.concatenate([r,1-r],-1).transpose(1,0,2),logits.transpose(1,0,2,3)


def loss(p,x,f,y,d):
    r,z = head(p,x,d)
    ll = _observed(z,y)[0]
    bias = ll.max(-1,keepdims=True)
    return -(mx.log((r*mx.exp(ll-bias)).sum(-1))+bias[...,0]).mean()


class FastLoop(LoopAdam):
    def __init__(self,net,damped=False):
        super().__init__(net,3,16)
        if damped:
            for tree in (self.params,self.m,self.v):
                tree["step"] = mx.zeros((1,))
        self.grad = mx.value_and_grad(loss)

    def step(self,batch,depth,i):
        # FastAdam's old depth cap would silently skip the deeper graphs.
        from .srn_backprop import CompiledAdam
        return CompiledAdam.step(self,batch,depth,i)
