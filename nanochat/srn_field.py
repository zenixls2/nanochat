"""R102: joint finite field with one last-round history shared across depths."""
import mlx.core as mx
from .srn_wave import norm,ffn,_observed


def rotate(h,angle):
    a,b = mx.split(h,2,-1)
    c,s = mx.cos(angle),mx.sin(angle)
    return mx.concatenate([a*c-b*s,a*s+b*c],-1)


def field(q,k,v,prefix):
    value = mx.concatenate([v,mx.ones_like(v[...,:1])],-1)
    table = mx.cumsum(k[...,None]*value[...,None,:],axis=1)
    if prefix is not None:
        table = table+prefix
    z = (q[...,None]*table).sum(-2)
    return z[...,:32]/z[...,32:],table[:,-1:]


def dense(q,k,v,prefix):
    if prefix is None:
        allk,allv = k,v
    else:
        allk,allv = (mx.concatenate([a,b],1) for a,b in zip(prefix,(k,v)))
    w = q@allk.swapaxes(-1,-2)
    mask = mx.arange(allk.shape[1])[None,:]<=mx.arange(allk.shape[1]-16,allk.shape[1])[:,None]
    w = mx.where(mask,w,0.)
    return (w/w.sum(-1,keepdims=True))@allv,(allk,allv)


def chunk(p,ids,state=None,arm="field",depth=4):
    assert ids.shape[1]==16 and depth>=1
    assert arm in ("field","dense","reset","flat","straight","nolocal")
    h = p["E"][ids]
    b = mx.softmax(norm(h)@p["init_b"],-1)
    prefix,tail = state if state is not None else (None,mx.zeros_like(h[:,:6]))
    if arm=="reset":
        prefix = None
    for i in range(depth+1):
        s = "2" if i else ""
        r = norm(h)*p["gain"+s]
        q,k,v,t = mx.split(r@p["memory"+s],[4,8,40],-1)
        if i<depth:
            transition = mx.softmax(t.reshape(*b.shape,4),-1)
            b = (b[...,None,:]@transition)[...,0,:]
        weight = 1+b if arm!="flat" else 1.
        q,k = mx.softmax(q,-1)*weight,mx.softmax(k,-1)*weight
        obs,new = (dense if arm=="dense" else field)(q,k,v,prefix)
        if arm!="nolocal":
            window = mx.concatenate([tail,v],1)
            obs = obs+window[:,5:21]@p["lag"+s]
            for j in range(5):
                obs = obs+window[:,4-j:20-j]*p["near"+s][j]
        if i and arm!="straight":
            h = rotate(h,p["angle"])
        h = h+obs@p["read"+s]
        h = h+ffn(p,h,s)
    return h,(new,v[:,-6:])


def heads(p,x,arm="field",depth=4):
    assert len(x)%16==0
    rows,state = [],None
    for t in range(0,len(x),16):
        h,state = chunk(p,x[t:t+16].T,state,arm,depth)
        rows.append(h)
    u = norm(mx.concatenate(rows,1))
    r = mx.sigmoid(u@p["route"])
    z = mx.stack([u@p["out"],u@p["other"]],-2)@p["E"].T
    return mx.concatenate([r,1-r],-1),z+p["gate"][x.T%16][...,None,:]


def probabilities(p,x,arm="field",depth=4):
    r,z = heads(p,x,arm,depth)
    return (r[...,None]*mx.softmax(z,-1)).sum(-2)


def loss(p,x,y):
    r,z = heads(p,x)
    ll = _observed(z,y.T)[0]
    high = ll.max(-1,keepdims=True)
    return -(mx.log((r*mx.exp(ll-high)).sum(-1))+high[...,0]).mean()
