"""R84. Depth-major emissions, batch-major cache, time-major inputs."""
import mlx.core as mx
from .srn_exits import layers,commit,norm,WEIGHTS,ExitAdam,_observed


def transport(p,u,reset=False):
    first = mx.sigmoid(u[0]@p["route"])
    mass = [mx.concatenate([first,1-first],-1)]
    if len(u)>1:
        a = mx.sigmoid(u[1:]@(p["route"]+p["path"]))
        kernels = mx.stack([a,1-a],-1)
        for k in kernels:
            mass.append(k.mean(-2) if reset else (mass[-1][...,None]*k).sum(-2))
    return mx.stack(mass)


def exits(p,x,ds,depth,reset=False):
    state = None
    for c,t in enumerate(range(0,len(x),16)):
        ids = x[t:t+16]
        hs,corrections = [],[]
        for h,diff,slots,tail in layers(p,ids,state,depth):
            hs.append(h)
            corrections.append(diff)
        state = commit(state,slots,tail,ds[c])
        h = mx.stack(hs)
        u = norm(h)
        mass = transport(p,u,reset)
        a = norm(h+mx.stack(corrections))@p["out"]
        b = u@p["other"]
        logits = mx.stack([a,b],-2)@p["E"].T+p["gate"][ids.T%16][...,None,:]
        yield t,mass,logits


def loss(p,x,ds,y,depth):
    weights = mx.array(WEIGHTS)[:,None,None]
    total = 0.
    for t,r,z in exits(p,x,ds,depth):
        targets = mx.broadcast_to(y[t:t+16].T,z.shape[:-2])
        ll = _observed(z,targets)[0]
        bias = ll.max(-1,keepdims=True)
        lp = mx.log((r*mx.exp(ll-bias)).sum(-1))+bias[...,0]
        total = total-(weights*lp).sum()
    return total/y.size


class PathAdam(ExitAdam):
    def __init__(self,net):
        super().__init__(net)
        for tree in (self.params,self.m,self.v):
            tree["path"] = mx.zeros((32,2))
        self.grad = mx.value_and_grad(loss)
