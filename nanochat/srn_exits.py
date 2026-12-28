"""R83 shared exits. Inputs and targets are time major; states are batch major."""
import mlx.core as mx
from .srn_lastkv_fast import FastLoop, norm, reads, update, _observed

WEIGHTS = (.05,.15,.45,.35)


def begin(p,x,state):
    e = p["E"][x.T]
    old,prev,tail = state if state is not None else (None,None,e[:,:1])
    h = e+mx.concatenate([tail,e[:,:-1]],1)@p["lag"]
    start = (0 if old is None else old.shape[1])+(0 if prev is None else prev[0].shape[1])
    lag = mx.arange(start,start+len(x))[:,None]-mx.arange(start+len(x))[None,:]
    return h,lag,old,prev,e[:,-1:]


def radius(h):
    return mx.tanh(.125*mx.log(mx.mean(h*h,-1,keepdims=True)+1e-5))


def rotate(h,a):
    x,y = mx.split(h,2,-1)
    sq = a*a
    c,s = (1-sq)/(1+sq),2*a/(1+sq)
    return mx.concatenate([c*x-s*y,s*x+c*y],-1)


def write_memory(p,ell,features):
    width = ell.shape[-1]
    vb = (features@p["write"])*(features.shape[-1]**-.5)
    v,b = mx.split(vb,2,-1)
    w = mx.sigmoid(b)*v
    if "novelty" in p:
        parallel = ell*((ell*w).sum(-1,keepdims=True)/((ell*ell).sum(-1,keepdims=True)+1e-5))
        gains = 2*mx.sigmoid((features@p["novelty"])*((64+width)**-.5))
        w = gains[...,:1]*parallel+gains[...,1:]*(w-parallel)
    return ell+w


def layers(p,x,state,depth,*,evidence=None,mode="both",trace=None,scales=None,metal=False):
    pair_read = reads
    if metal:
        from .srn_metal import reads as pair_read
        assert mode=="fixed" and "write" in p and evidence is not None and trace is None
    h,lag,old,prev,tail = begin(p,x,state)
    slots = []
    for i in range(depth+1):
        s = "2" if i else ""
        z = norm(h)
        qkv = z@p["memory"+s]
        if i and scales is not None:
            if i==1:
                ell = .5*mx.log(mx.mean(h*h,-1,keepdims=True)+1e-5)
                if "write" in p:
                    ell = mx.concatenate([ell,mx.zeros((*ell.shape[:-1],p["centers"].shape[1]-1))],-1)
            scale = .25*(ell-p["centers"][i-1])
            lift = scale@p["radius_qk"] if "write" in p else scale*p["radius_qk"]
            qkv = mx.concatenate([qkv[...,:16]+lift,qkv[...,16:]],-1)
        elif i and "radius_qk" in p:
            qkv = mx.concatenate([qkv[...,:16]+radius(h)*p["radius_qk"],qkv[...,16:]],-1)
        here = qkv[...,8:]
        slots.append(here)
        kv = here
        if prev is not None and not (metal and i>1):
            near = prev[i]+mx.sigmoid(p["blend"][min(i,1)])*(prev[-1]-prev[i])
            kv = mx.concatenate(([old] if old is not None else [])+[near,here],1)
        q = qkv[...,:8]
        if evidence is not None and i==1:
            evidence.append(here)
            anchor = mx.concatenate(evidence,1) if len(evidence)>1 else here
        if evidence is not None and i>1 and mode=="fixed":
            att = pair_read(q,anchor,lag,p["position2"],p["short"])@p["read2"]
        elif evidence is not None and i>1 and mode!="off":
            if mode=="reference":
                dynamic,fixed = [reads(q,k,lag,p["position2"],p["short"]) for k in (kv,anchor)]
            else:
                both = reads(mx.concatenate([q,q],0),mx.concatenate([kv,anchor],0),
                             lag,p["position2"],p["short"])
                dynamic,fixed = mx.split(both,2,0)
            att = (dynamic+mx.sigmoid(p["persistent"])*(fixed-dynamic))@p["read2"]
        else:
            att = (pair_read if i else reads)(q,kv,lag,p["position"+s],p["short"] if i else None)@p["read"+s]
        if i:
            att,short = mx.split(att,2,1)
        if metal=="glu":
            from .srn_metal import glu
            a = h+z+att
            after = a+glu(norm(a)@p["glu"+s])@p["down"+s]
            if "step" in p and i>=3:
                after = h+mx.sigmoid(p["step"])*(after-h)
        else:
            after = update(p,s,h,z,att,i)
        if evidence is not None and i>1 and mode!="undamped":
            after = h+mx.sigmoid(p["damping"])*(after-h)
        if i and scales is not None:
            before = ell
            if "write" in p:
                features = mx.concatenate([z,norm(att),scale],-1)
                ell = write_memory(p,ell,features)
            else:
                ell = ell+(z@p["innovation"])*(32**-.5)
            scales.append(.25*(ell-p["centers"][i]))
            if not metal or "turn" in p:
                after = rotate(h,p["turn"])+(after-h)
        if trace is not None and i:
            row = (h,after,q,kv,anchor if evidence is not None else None,lag)
            trace.append(row if scales is None else (*row,before,ell))
        h = after
        if i:
            yield h,short-att,slots,tail


def commit(state,slots,tail,d):
    old = None
    if state is not None:
        old,prev,_ = state
        old = prev[-1] if old is None else mx.concatenate([old,prev[-1]],1)
    # Clamp unavailable layers to the last executed layer, per sequence.
    kept = [slots[0],slots[1]]
    for i in range(2,max(5,len(slots))):
        kept.append(mx.where(d[:,None,None]>=i,slots[i],kept[-1]) if i<len(slots) else kept[-1])
    return old,kept,tail


def project(p,x,h,diff):
    u = norm(h)
    r = mx.sigmoid(u@p["route"])
    reps = mx.stack([norm(h+diff)@p["out"],u@p["other"]],2)
    return mx.concatenate([r,1-r],-1),reps@p["E"].T+p["gate"][x.T%16][...,None,:]


def logprob(r,z,y):
    ll = mx.take_along_axis(z,y.T[...,None,None],-1)[...,0]-mx.logsumexp(z,-1)
    return mx.logsumexp(mx.log(r)+ll,-1)


def loss(p,x,depths,y,depth):
    state = None
    sums = 0.
    for c,t in enumerate(range(0,len(x),16)):
        sl = slice(t,t+16)
        for j,(h,diff,slots,tail) in enumerate(layers(p,x[sl],state,depth)):
            r,z = project(p,x[sl],h,diff)
            ll = _observed(z,y[sl].T)[0]
            bias = ll.max(-1,keepdims=True)
            sums = sums-WEIGHTS[j]*(mx.log((r*mx.exp(ll-bias)).sum(-1))+bias[...,0]).sum()
        state = commit(state,slots,tail,depths[c])
    return sums/y.size


class ExitAdam(FastLoop):
    def __init__(self,net):
        super().__init__(net)
        self.grad = mx.value_and_grad(loss)
