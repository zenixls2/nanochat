"""R75: causal vector/site models; all likelihoods marginalize the 80 states."""
import math
import numpy as np
import mlx.core as mx
from .srn_backprop import init, weights, read_kernels, transport, CompiledAdam

SELECTED = "em"  # embedding + dual memory; training uses Adam, not EM.
COMPACT = "cmfulrw"
VECTOR = COMPACT+"X"
COUPLED = COMPACT+"Y"
MULTI = COMPACT+"YZ"


def rms(h):
    return h*mx.rsqrt(mx.mean(h*h,-1,keepdims=True)+1e-5)


def initialize(net,arm):
    p = init(net)
    if arm=="base":
        return p
    p["gate"] = p["gate"][:16]
    if arm=="small":
        return p
    rng = np.random.default_rng(75)
    def matrix(n,m,scale=1.):
        return mx.array((rng.standard_normal((n,m))*scale/math.sqrt(n)).astype("float32"))
    p.update(E=matrix(1024,32,6),site=matrix(16,32,.3),out=mx.zeros((32,32)))
    if "q" in arm:
        p.update(qkv=matrix(32,48),wo=matrix(32,32,.4))
        p["qkv"] = mx.concatenate([mx.zeros((32,8)),p["qkv"][:,8:]],1)
    if "f" in arm:
        p.update(glu=matrix(32,128),down=matrix(64,32,.4))
    if "m" in arm:
        p.update(memory=matrix(32,48),read=matrix(32,32,.4),position=mx.zeros((16,)))
    if "a" in arm:
        p["stop"] = matrix(32,1,.1)
    if arm.startswith("c"):
        p.pop("out")
        if "f" in arm:
            p.update(glu=matrix(32,96),down=matrix(48,32,.4))
        if "w" in arm:
            p["position"] = mx.zeros((48,))
        if "u" in arm:
            for name in ("memory","read","position","glu","down"):
                if name in p:
                    p[name+"2"] = mx.array(p[name])
        if "l" in arm:
            p["lag"] = matrix(32,32,.3)
        p["out"] = mx.zeros((32,32))
        if "X" in arm:
            for name in ("site","pi","t","s","b","query","key","value","accept"):
                del p[name]
        if "Z" in arm:
            p["position"] = mx.zeros((12,))
        if "N" in arm:
            for suffix in ("","2"):
                for name in ("position","memory","read"):
                    del p[name+suffix]
        if "W" in arm:
            for suffix in ("","2"):
                p["glu"+suffix] = matrix(32,672)
                p["down"+suffix] = matrix(336,32,.4)
    return p


def retrieve(p,e,h,suffix=""):
    # Each position reads the last 16 shifted inputs and a positive-feature
    # associative memory of earlier inputs. No cross-example state.
    W = p["memory"+suffix]
    pos = p["position"+suffix]
    z = rms(e)@W
    q = (rms(h.mean(-2))@W[:,:8]).transpose(1,0,2)
    k,v = z[...,8:16].transpose(1,0,2),z[...,16:].transpose(1,0,2)
    t = mx.arange(len(e))
    lag = t[:,None]-t[None,:]
    logits = (q@k.transpose(0,2,1))/math.sqrt(8)
    logits = logits+pos[mx.clip(lag,0,len(pos)-1)]
    mask = (lag>=0)&(lag<len(pos))
    local = mx.softmax(mx.where(mask,logits,-float("inf")),axis=-1)@v
    # Normalized kernel attention; same result as prefix sums of phi(k) v^T.
    old = (mx.sigmoid(q)@mx.sigmoid(k).transpose(0,2,1))*(lag>=len(pos))
    persistent = (old@v)/(old.sum(-1,keepdims=True)+1e-6)
    return ((local+persistent)@p["read"+suffix]).transpose(1,0,2)


def compact(p,e,kernels,arm,belief=None):
    h = e
    if "lag" in p:
        h = h+mx.concatenate([e[:1],e[:-1]])@p["lag"]
    for i,P in enumerate(kernels):
        suffix = "2" if i and "glu2" in p else ""
        read = retrieve(p,h,h[...,None,:],suffix) if "memory" in p else 0
        base = h+rms(h) if "r" in arm else h
        h = base+read
        if P is not None:
            if belief is not None:
                belief = (belief[...,None,:]@P)[...,0,:]
            h = h+(P.mean(-2) if belief is None else belief)@p["site"]
        if "glu" in p:
            z = rms(h)@p["glu"+suffix]
            a,b = mx.split(z,2,axis=-1)
            h = h+((a*mx.sigmoid(a)*b)@p["down"+suffix])
    return h


def encode(p,x,f,d,arm,*,hidden=False,reference=False):
    if "X" in arm:
        h = compact(p,p["E"][x],[None]*min(d,2),arm)
        vec = rms(h)@p["out"]
        return None,None,[],p["gate"][x%16]+vec@p["E"].T,h if hidden else vec
    w = weights(p)
    depth = min(2,d)
    kernels = read_kernels(w,x,depth,False,True)
    gate = f@p["gate"] if arm=="base" else p["gate"][x%16]
    A = (w["t"][:,:,None,:]*w["s"].transpose(1,2,0)[:,None]).reshape(80,80)
    if arm in ("base","small"):
        return w["pi"],A,kernels,gate,None
    e = p["E"][x]
    if arm.startswith("c"):
        belief = None
        if "Y" in arm and depth:
            # Auxiliary observation model sees only shifted input x, including BOS.
            from .srn_r75_filter import filtered
            u = mx.sigmoid(rms(e)@p["site"].T)+1e-5
            if reference:
                r,rows = w["pi"],[]
                for obs in u:
                    a = r*mx.tile(obs,(1,5))
                    rows.append(a/a.sum(-1,keepdims=True))
                    r = rows[-1]@A
                post = mx.stack(rows)
            else:
                post = filtered(w["pi"],A,u)
            belief = post.reshape(*x.shape,5,16).sum(-2)
        h = compact(p,e,kernels,arm,belief)
        vec = rms(h)@p["out"]
        return w["pi"],A,kernels,gate+vec@p["E"].T,h if hidden else vec
    h = e[...,None,:]+p["site"]
    for i,kernel in enumerate(kernels):
        r = rms(h)
        delta = kernel@r
        if "qkv" in p:
            z = r@p["qkv"]
            q,k,v = z[...,:8],z[...,8:16],z[...,16:]
            kernel = mx.softmax(mx.log(kernel)+(q@mx.swapaxes(k,-1,-2))/math.sqrt(8),axis=-1)
            delta = (kernel@v)@p["wo"]
        if "memory" in p:
            delta = delta+retrieve(p,e,h)[...,None,:]
        new = h+delta
        if "glu" in p:
            z = rms(new)@p["glu"]
            new = new+((z[...,:64]*mx.sigmoid(z[...,:64])*z[...,64:])@p["down"])
        if i==1 and "stop" in p:
            # Soft causal halt; both branches evaluated during training.
            a = mx.sigmoid(rms(h.mean(-2))@p["stop"])[...,None]
            new = h+a*(new-h)
            kernel = (1-a)*kernels[0]+a*kernel
        h = new
        kernels[i] = kernel
    vec = rms(h)@p["out"]
    if "j" not in arm:
        gate = gate+vec.mean(-2)@p["E"].T
    return w["pi"],A,kernels,gate,h if hidden else vec


def emission(p,gate,h,arm,y=None):
    # y selects an outcome only after the corresponding normalization.
    if "j" in arm:
        prob = mx.softmax(p["b"]+gate[...,None,:]+h@p["E"].T,axis=-1)
        if y is None:
            return prob
        ids = mx.broadcast_to(y[...,None,None],(*y.shape,16,1))
        return mx.take_along_axis(prob,ids,axis=-1)[...,0]
    b = mx.softmax(p["b"],axis=-1)
    g = mx.exp(gate-gate.max(-1,keepdims=True))
    z = g@b.T
    if y is None:
        return g[...,None,:]*b/z[...,None]
    return b.T[y]*mx.take_along_axis(g,y[...,None],axis=-1)/z


def sequence(pi,A,u):
    r = pi
    terms = []
    for t in range(len(u)):
        post = r*mx.tile(u[t],(1,5))
        z = post.sum(-1,keepdims=True)
        terms.append(mx.log(z))
        r = (post/z)@A
    return -mx.stack(terms).mean()


def objective(p,x,f,y,d,arm,fused=False):
    pi,A,path,g,h = encode(p,x,f,d,arm)
    if "X" in arm:
        return (mx.logsumexp(g,-1)-mx.take_along_axis(g,y[...,None],axis=-1)[...,0]).mean()
    u = transport(path,emission(p,g,h,arm,y),d,"cap")
    if fused:
        from .srn_r75_filter import sequence_nll
        return sequence_nll(pi,A,u)
    return sequence(pi,A,u)


def predict(p,x,f,d,arm):
    """Full-vocabulary oracle. No current targets in the API."""
    pi,A,path,g,h = encode(p,x,f,d,arm,reference=True)
    if "X" in arm:
        return mx.softmax(g,axis=-1)
    emit = emission(p,g,h,arm)
    if d:
        P = path[-1]
        for _ in range(d-2):
            P = P@path[-1]
        if d>=2:
            P = path[0]@P
        emit = P@emit
    r = mx.broadcast_to(pi,(x.shape[1],80))
    out = []
    for t in range(len(x)):
        out.append((r.reshape(-1,5,16).sum(1)[:,None,:]@emit[t])[:,0])
        if t+1<len(x):
            ids = mx.broadcast_to(x[t+1,:,None,None],(x.shape[1],16,1))
            e = mx.take_along_axis(emit[t],ids,axis=-1)[...,0]
            post = r*mx.tile(e,(1,5))
            r = (post/post.sum(-1,keepdims=True))@A
    return mx.stack(out)


class ReprAdam(CompiledAdam):
    def __init__(self,net,arm,fused=False):
        self.params = initialize(net,arm)
        self.m = {k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v = self.m.copy()
        self.graphs = {}
        self.grad = mx.value_and_grad(lambda p,x,f,y,d: objective(p,x,f,y,d,arm,fused))


def next_token(params,prefix,arm=SELECTED):
    """Selected R75/R76 checkpoint; R76 beyond 63 tokens is extrapolation."""
    if arm not in (SELECTED,COMPACT) or len(prefix)>(127 if arm==COMPACT else 63) or any(not 0<=i<1015 for i in prefix):
        raise ValueError("invalid arm, context length or BPE input")
    if ("lag" in params)!=(arm==COMPACT):
        raise ValueError("checkpoint and arm disagree")
    x = mx.array([1015,*prefix],dtype=mx.int32)[:,None]
    return predict(params,x,None,16,arm)[-1,0]
