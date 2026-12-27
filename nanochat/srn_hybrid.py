"""R78: prefix-conditioned mixtures over the R77 vector backbone."""
import mlx.core as mx
from .srn_repr import VECTOR, initialize, compact, rms
from .srn_backprop import CompiledAdam

ARMS = ("vector","loop","mix","recur","hybrid")


def init(net,arm):
    assert arm in ARMS
    p = initialize(net,VECTOR+"W")
    if arm in ("loop","hybrid"):
        p["R"] = mx.eye(32)*.05
    if arm in ("mix","recur","hybrid"):
        for k in ("","2"):
            a,b = mx.split(p["glu"+k],2,-1)
            p["glu"+k] = mx.concatenate([a[:,:335],b[:,:335]],-1)
            p["down"+k] = p["down"+k][:335]
        p["other"] = mx.zeros_like(p["out"])
        p["route"] = p["lag"][:,:1 if arm=="mix" else 2]
    return p


def head(p,x,d):
    h = rms(compact(p,p["E"][x],[None]*min(2,d),VECTOR+"W"))
    if "R" in p:
        for _ in range(d):
            h = rms(h+.125*mx.tanh(h@p["R"]))
    gate = p["gate"][x%16]
    a = gate+(h@p["out"])@p["E"].T
    if "other" not in p:
        return a,None,None
    b = gate+(h@p["other"])@p["E"].T
    r = mx.sigmoid(h@p["route"])
    return a,b,mx.stack([r,1-r],axis=-1)


def prior(A,u):
    """Return predictive (pre-observation) probabilities, time major."""
    if A.shape[-2]==1:
        return A[...,0,:]
    m = A[:-1]*u[:-1,...,None,:]
    k = 1
    while k<len(m):
        pairs = m[:-k]@m[k:]
        pairs = pairs/pairs.sum((-1,-2),keepdims=True)
        m = mx.concatenate([m[:k],pairs],0)
        k *= 2
    f = m.sum(-2)
    post = f/f.sum(-1,keepdims=True)
    prev = mx.concatenate([mx.full((1,u.shape[1],2),.5),post])
    return (prev[...,None,:]@A)[...,0,:]


def nll(p,x,f,y,d):
    a,b,A = head(p,x,d)
    def log_observed(g):
        return mx.take_along_axis(g,y[...,None],axis=-1)[...,0]-mx.logsumexp(g,-1)
    la = log_observed(a)
    if b is None:
        return -la.mean()
    logs = mx.stack([la,log_observed(b)],-1)
    offset = logs.max(-1,keepdims=True)
    u = mx.exp(logs-offset)
    z = (prior(A,u)*u).sum(-1)
    return -(mx.log(z)+offset[...,0]).mean()


def predict(p,x,d=16):
    """Serial oracle; only shifted inputs. Suitable for generation."""
    a,b,A = head(p,x,d)
    if b is None:
        return mx.softmax(a,-1)
    e = mx.stack([mx.softmax(a,-1),mx.softmax(b,-1)],-2)
    r = mx.full((x.shape[1],2),.5)
    out = []
    for t in range(len(x)):
        q = (r[...,None]*A[t]).sum(-2)
        out.append((q[...,None]*e[t]).sum(-2))
        if t+1<len(x):
            ids = mx.broadcast_to(x[t+1,:,None,None],(x.shape[1],2,1))
            post = q*mx.take_along_axis(e[t],ids,axis=-1)[...,0]
            r = post/post.sum(-1,keepdims=True)
    return mx.stack(out)


class HybridAdam(CompiledAdam):
    def __init__(self,net,arm):
        self.params = init(net,arm)
        self.m = {k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v = self.m.copy()
        self.graphs = {}
        self.grad = mx.value_and_grad(nll)
