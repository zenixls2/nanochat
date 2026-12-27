"""Tied R80-E refinement, with completed-chunk LastKV and FP32 BPTT."""
import mlx.core as mx
from .srn_inside import InsideAdam
from .srn_mix_fast import _observed
from .srn_repr import rms


def read(q,kv,lag,pos,proj):
    k,v = kv[...,:8],kv[...,8:]
    logits = (q@k.transpose(0,2,1))*(8**-.5)+pos[mx.clip(lag,0,len(pos)-1)]
    local = mx.softmax(mx.where((lag>=0)&(lag<len(pos)),logits,-float("inf")),-1)@v
    old = (mx.sigmoid(q)@mx.sigmoid(k).transpose(0,2,1))*(lag>=len(pos))
    remote = (old@v)/(old.sum(-1,keepdims=True)+1e-6)
    return (local+remote)@proj


def chunk(p,x,rounds,state=None):
    """Process a time-major shifted chunk. Commit returned state only at a boundary.

    For partial decoding replay the open chunk against the last committed state.
    State is (older final KV, previous layer KVs, last input embedding).
    """
    assert rounds>=1 and len(x)
    e = p["E"][x].transpose(1,0,2)
    old,prev,tail = state if state is not None else (None,None,e[:,:1])
    assert prev is None or len(prev)==rounds+1
    h = e+mx.concatenate([tail,e[:,:-1]],1)@p["lag"]
    offset = (0 if old is None else old.shape[1])+(0 if prev is None else prev[-1].shape[1])
    lag = mx.arange(offset,offset+len(x))[:,None]-mx.arange(offset+len(x))[None,:]
    layers = []
    for i in range(rounds+1):
        s = "2" if i else ""
        z = rms(h)
        qkv = z@p["memory"+s]
        q,here = qkv[...,:8],qkv[...,8:]
        layers.append(here)
        kv = here
        if prev is not None:
            near = prev[-1]
            if i!=rounds:
                g = mx.sigmoid(p["blend"][min(i,1)])
                near = prev[i]+g*(near-prev[i])
            kv = mx.concatenate(([old] if old is not None else [])+[near,here],1)
        att = read(q,kv,lag,p["position"+s],p["read"+s])
        previous = h
        h = h+z+att
        a,b = mx.split(rms(h)@p["glu"+s],2,-1)
        h = h+(a*mx.sigmoid(a)*b)@p["down"+s]
        if "step" in p and i>=3:
            h = previous+mx.sigmoid(p["step"])*(h-previous)
    diff = read(q,kv,lag,p["short"],p["read2"])-att
    if prev is not None:
        old = prev[-1] if old is None else mx.concatenate([old,prev[-1]],1)
    return h,diff,(old,layers,e[:,-1:])


def head(p,x,rounds=3,size=16):
    # size=None gives full parallel per-layer attention.
    size = size or len(x)
    state,hs,ds = None,[],[]
    for t in range(0,len(x),size):
        h,diff,state = chunk(p,x[t:t+size],rounds,state)
        hs.append(h)
        ds.append(diff)
    h = mx.concatenate(hs,1).transpose(1,0,2)
    diff = mx.concatenate(ds,1).transpose(1,0,2)
    r = mx.sigmoid(rms(h)@p["route"])
    u = mx.stack([rms(h+diff)@p["out"],rms(h)@p["other"]],-2)
    return mx.concatenate([r,1-r],-1),u@p["E"].T+p["gate"][x%16][...,None,:]


def predict(p,x,rounds=3,size=16):
    r,z = head(p,x,rounds,size)
    return (r[...,None]*mx.softmax(z,-1)).sum(-2)


def loss(p,x,y,rounds,size):
    r,z = head(p,x,rounds,size)
    ll = _observed(z,y)[0]
    bias = ll.max(-1,keepdims=True)
    return -(mx.log((r*mx.exp(ll-bias)).sum(-1))+bias[...,0]).mean()


class LoopAdam(InsideAdam):
    def __init__(self,net,rounds,size):
        super().__init__(net,"E",75)
        if size:
            for tree in (self.params,self.m,self.v):
                tree["blend"] = mx.zeros((2,))
        self.grad = mx.value_and_grad(lambda p,x,f,y,d: loss(p,x,y,rounds,size))
