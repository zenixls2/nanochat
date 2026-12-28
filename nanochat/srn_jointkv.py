"""R97: one history for all layers; batch-major chunks, time-major inputs."""
import mlx.core as mx
from .srn_wave import norm,ffn,_observed


def moments(b):
    return mx.stack([b[...,2]+b[...,3],b[...,1]+b[...,3],b[...,3]],-1)


def joint(m):
    x,y,c = (m[...,i] for i in range(3))
    return mx.stack([1-x-y+c,y-c,x-c,c],-1)


def split(x):
    return x.reshape(*x.shape[:2],4,8).transpose(0,2,1,3)


def merge(x):
    return x.transpose(0,2,1,3).reshape(x.shape[0],x.shape[2],32)


def rotate(x,t,scale=1.):
    return mx.fast.rope(x,8,traditional=True,base=10000.,scale=scale,offset=t)


def encode(p,h,b,t):
    # First three rows of I_32 form an orthonormal codebook.
    k = (norm(h)*p["gain2"])@p["memory2"][:,32:64]
    k = mx.concatenate([k[...,:3]+moments(b),k[...,3:]],-1)
    return rotate(split(k),t),split(h)


def decode(p,k,v,t):
    h = merge(v)
    base = (norm(h)*p["gain2"])@p["memory2"][:,32:35]
    return h,joint(merge(rotate(k,t,-1.))[...,:3]-base)


def block(p,ids,history,t,arm,trace=None):
    assert arm in ("entry","exit","recover","plain","product","product_exit")
    active = arm!="plain"
    h = p["E"][ids]
    if active:
        b = mx.softmax(norm(h)@p["init_b"],-1)
        if arm in ("product","product_exit"):
            m = moments(b)
            b = joint(mx.concatenate([m[...,:2],m[...,0:1]*m[...,1:2]],-1))
    n = ids.shape[1]
    lag = mx.arange(t,t+n)[:,None]-mx.arange(t+n)
    bias = mx.concatenate([mx.zeros((1,)),p["bias"]])[mx.clip(lag,0,23)]
    mask = mx.where(lag>=0,bias,-float("inf"))
    for i in range(5):
        s = "2" if i else ""
        r = norm(h)*p["gain"+s]
        if active:
            m = moments(b)
            r = r+m@p["lift"]
        q,k,v = mx.split(r@p["memory"+s],3,-1)
        q,k,v = rotate(split(q),t),rotate(split(k),t),split(v)
        kh,vh = (k,v) if history is None else (
            mx.concatenate([history[0],k],2),mx.concatenate([history[1],v],2))
        w = mx.softmax((q@kh.swapaxes(-1,-2))*(8**-.5)+mask,-1)
        o = merge(w@vh)@p["read"+s]
        a = h+o
        if active:
            z = (mx.concatenate([r,o],-1)@p["latent"])@p["edges"]
            T = mx.softmax(z.reshape(*ids.shape,4,4)+p["bias_b"],-1)
            b = (b[...,None,:]@T)[...,0,:]
            new = moments(b)
            if arm in ("product","product_exit"):
                new = mx.concatenate([new[...,:2],new[...,0:1]*new[...,1:2]],-1)
                b = joint(new)
            a = a+(new-m)@p["feedback"]
            if trace is not None:
                trace.append((i,T,b))
        h = a+ffn(p,a,s)
    if arm in ("exit","product_exit"):
        kv = (norm(h)*p["gain2"]+moments(b)@p["lift"])@p["memory2"][:,32:]
        k,v = mx.split(kv,2,-1)
        k,v = rotate(split(k),t),split(v)
    elif arm=="recover":
        k,v = encode(p,h,b,t)
        if trace is not None:
            trace.append(("cache",h,b,k,v))
    return h,(k,v)


def heads(p,x,arm,trace=None):
    history = None
    rows = []
    for t in range(0,len(x),16):
        h,kv = block(p,x[t:t+16].T,history,t,arm,trace)
        history = kv if history is None else tuple(mx.concatenate([a,b],2) for a,b in zip(history,kv))
        rows.append(h)
    u = norm(mx.concatenate(rows,1))
    r = mx.sigmoid(u@p["route"])
    out = mx.stack([u@p["out"],u@p["other"]],-2)
    return mx.concatenate([r,1-r],-1),out@p["E"].T+p["gate"][x.T%16][...,None,:]


def probabilities(p,x,arm,trace=None):
    mass,z = heads(p,x,arm,trace)
    return (mass[...,None]*mx.softmax(z,-1)).sum(-2)


def loss(p,x,y,arm):
    mass,z = heads(p,x,arm)
    ll = _observed(z,y.T)[0]
    base = ll.max(-1,keepdims=True)
    return -(mx.log((mass*mx.exp(ll-base)).sum(-1))+base[...,0]).mean()
