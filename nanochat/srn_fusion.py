"""R88 conditional state fusion. Time-major inputs, batch-major reads."""
import mlx.core as mx
from .srn_exits import radius
from .srn_depth_mix import DepthAdam,prior,transport,layers,norm,commit,_observed


def fuse(v,a,gain,explicit=False):
    mass = a.sum(0)
    t = v*(a/mx.maximum(mass,1e-30))[...,None]
    h = t.sum(0)
    if explicit:
        pairs = 2*sum(t[i]*t[j] for i in range(4) for j in range(i))
    else:
        pairs = h*h-(t*t).sum(0)
    return h+gain*pairs,mass


def forward(p,x,ds,gain=.125,explicit=False,mode="both",trace=None,memories=None,metal=False):
    state = None
    radial = "radius_qk" in p
    if radial:
        mode = "fixed"
    evidence = [] if radial or "persistent" in p else None
    for c,t in enumerate(range(0,len(x),16)):
        ids = x[t:t+16]
        hs,short = [],[]
        scales = [] if "innovation" in p or "write" in p else None
        for h,diff,slots,tail in layers(p,ids,state,4,evidence=evidence,mode=mode,trace=trace,scales=scales,metal=metal):
            hs.append(h)
            short.append(h+diff)
        state = commit(state,slots,tail,ds[c])
        u = norm(mx.stack(hs))
        a = prior(p,u[0])[...,None]*transport(p,u)
        v = mx.stack([norm(mx.stack(short)),u],-2)
        if "write" in p:
            bank = mx.stack(scales)
            if memories is not None:
                memories.append(bank)
            v = v+(bank@p["radius_out"])[...,None,:]
        elif scales is not None:
            v = v+mx.stack(scales)[...,None,:]*p["radius_out"]
        elif radial:
            v = v+radius(mx.stack([mx.stack(short),mx.stack(hs)],-2))*p["radius_out"]
        f,mass = fuse(v,a,gain,explicit)
        reps = mx.stack([f[...,0,:]@p["out"],f[...,1,:]@p["other"]],-2)
        logits = reps@p["E"].T+p["gate"][ids.T%16][...,None,:]
        yield t,mass,logits,u


def loss(p,x,ds,y,depth,gain=.125,mode="both",memories=None,metal=False):
    assert depth==4
    total = 0.
    for t,r,z,_ in forward(p,x,ds,gain,mode=mode,memories=memories,metal=metal):
        ll = _observed(z,y[t:t+16].T)[0]
        b = ll.max(-1,keepdims=True)
        total -= (mx.log((r*mx.exp(ll-b)).sum(-1))+b[...,0]).sum()
    return total/y.size


def predict(p,x,gain=.125):
    ds = mx.full((4,x.shape[1]),4)
    return mx.concatenate([(r[...,None]*mx.softmax(z,-1)).sum(-2)
                           for _,r,z,_ in forward(p,x,ds,gain)],1)


class FusionAdam(DepthAdam):
    def __init__(self,net):
        super().__init__(net)
        self.grad = mx.value_and_grad(loss)
