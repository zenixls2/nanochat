"""R85: protected variational depth inference, causal mixture prediction."""
import mlx.core as mx
from .srn_paths import PathAdam, transport
from .srn_exits import norm, layers, commit, _observed

FLOOR = .05


def prior(p,first):
    logits = first@p["depth_w"]+p["depth_b"]
    return (FLOOR+(1-4*FLOOR)*mx.softmax(logits,-1)).transpose(2,0,1)


def project_scores(scores):
    """Depth-first KL projection. At most three passes for four depths."""
    assert len(scores)==4
    a = mx.exp(scores-scores.max(0,keepdims=True))
    q = a/a.sum(0,keepdims=True)
    for _ in range(3):
        fixed = q<=FLOOR
        free = mx.where(fixed,0.,a)
        scale = (1.-FLOOR*fixed.sum(0,keepdims=True))/free.sum(0,keepdims=True)
        q = mx.where(fixed,FLOOR,free*scale)
    return q


def objective(scores):
    q = mx.stop_gradient(project_scores(scores))
    return (q*(mx.log(q)-scores)).sum(0)


def forward(p,x,ds,*,trajectory=False):
    state = None
    for c,t in enumerate(range(0,len(x),16)):
        ids = x[t:t+16]
        hs,diffs = [],[]
        for h,diff,slots,tail in layers(p,ids,state,4):
            hs.append(h)
            diffs.append(diff)
        state = commit(state,slots,tail,ds[c])
        h = mx.stack(hs)
        u = norm(h)
        pi = prior(p,u[0])
        r = transport(p,u)
        a = norm(h+mx.stack(diffs))@p["out"]
        b = u@p["other"]
        z = mx.stack([a,b],-2)@p["E"].T+p["gate"][ids.T%16][...,None,:]
        yield (t,pi,r,z,u) if trajectory else (t,pi,r,z)


def loss(p,x,ds,y,depth):
    assert depth==4
    total = 0.
    for t,pi,r,z in forward(p,x,ds):
        targets = mx.broadcast_to(y[t:t+16].T,z.shape[:-2])
        ll = _observed(z,targets)[0]
        bias = ll.max(-1,keepdims=True)
        lp = mx.log((r*mx.exp(ll-bias)).sum(-1))+bias[...,0]
        total = total+objective(mx.log(pi)+lp).sum()
    return total/y.size


def predict(p,x):
    ps = []
    for _,pi,r,z in forward(p,x,mx.full((4,x.shape[1]),4)):
        ps.append(((pi[...,None]*r)[...,None]*mx.softmax(z,-1)).sum((0,3)))
    return mx.concatenate(ps,1)


class DepthAdam(PathAdam):
    def __init__(self,net):
        super().__init__(net)
        for tree in (self.params,self.m,self.v):
            tree["depth_w"] = mx.zeros((32,4))
            tree["depth_b"] = mx.zeros((4,))
        self.grad = mx.value_and_grad(loss)
