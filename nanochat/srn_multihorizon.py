"""Signed posterior moments for R61 shifted-token horizons, MLX."""
import mlx.core as mx


HORIZONS = (1,2,4,8,16,32,64)


def _project(p,c):
    return c-p*c.sum(-1,keepdims=True)


def _reduce(x,net,edge=False):
    out = []
    for f in range(net.f):
        axes = tuple(j for j in range(net.f) if j!=f)
        if edge:
            axes += tuple(j+net.f for j in axes)
        out.append(x.sum(axes) if axes else x)
    return mx.stack(out)


def score(net,prefix,labels):
    """labels maps positive offset to token; return objective and logit scores."""
    if not labels or not all(isinstance(k,int) and 1<=k<=64 for k in labels):
        raise ValueError("offsets must be in 1..64")
    op = net.future()
    u,g,z,t = op.u,op.g,op.z,op.t
    p,h = op.w,net.bos
    known = []
    for token in prefix:
        v = op._id(token)
        e = u[:,v]*g[h,v]/z[h]
        r = p*e
        c = r.sum()
        p = (r/c)@t
        known.append((h,v,e,r,c,p))
        h = v
    w = mx.zeros_like(z).at[h].add(p[0])
    tape,losses = [],[]
    # No labels enter the predictive sweep. Keep all paths, including
    # continuations inconsistent with earlier evaluation endpoints.
    for k in range(1,max(labels)+1):
        j = u.T*(g.T @ (w/z))
        tape.append((w,j))
        w = j@t
        if k%8==0:
            mx.eval(w)
    b = mx.zeros_like(z)
    ht = mx.zeros_like(t)
    eu,eg,ex = mx.zeros_like(u),mx.zeros_like(g),mx.zeros_like(z)
    for k in reversed(range(1,len(tape)+1)):
        w,j = tape.pop()
        ht = ht+j.T@b
        l = b@t.T
        if k in labels:
            v = op._id(labels[k])
            prob = j[v].sum()
            losses.append(mx.log(prob))
            l = l.at[v].add(mx.ones_like(j[v])/(len(labels)*prob))
        a = u.T*l
        b = (g@a)/z
        eu = eu+(j*l).T
        eg = eg+g*((w/z)@a.T)
        ex = ex+w*b
        if k%8==1:
            mx.eval(ht,eu,eg,ex,b)
    b = b[h:h+1]
    for h,v,e,r,c,p in reversed(known):
        d = (b-(p*b).sum())/c
        ht = ht+r.T@d
        back = d@t.T
        credit = (r*back)[0]
        eu = eu.at[:,v].add(credit)
        eg = eg.at[h,v].add(credit.sum())
        ex = ex.at[h].add(credit)
        b = e*back
    init = _reduce((op.w*b).reshape(net.shape),net)
    base = net.move(mx.eye(len(t)).reshape(-1,*net.shape)).reshape(t.shape)
    ct = net.restart().T
    marked = base*(ct@ht@ct)/net.rho
    edge = _reduce(marked.reshape(net.shape*2),net,True)
    ratio = ex/z
    du = eu-u*(ratio.T@g)
    dg = eg-g*(ratio@u)
    gate = mx.zeros_like(net.g)
    for idx in net.addresses(mx.arange(net.v)):
        gate = gate.at[idx].add(dg)
    result = (mx.stack(losses).mean(),_project(net.pi,init),_project(net.a,edge),
              _reduce(du.reshape(*net.shape,net.v),net),gate)
    mx.eval(*result)
    return result


def update(net,prefix,labels,rate=.2):
    """Row-gauge centered log step. Frozen prior to all moment calculations."""
    value,di,da,db,dg = score(net,prefix,labels)
    def step(p,d,stochastic):
        x = mx.log(p)+rate*d
        if stochastic:
            return mx.softmax(x,axis=-1)
        x = mx.maximum(x-x.max(-1,keepdims=True),-14.)
        return mx.exp(x)
    params = [step(p,d,i<2) for i,(p,d) in enumerate(zip(
        (net.pi,net.a,net.b,net.g),(di,da,db,dg),strict=True))]
    if not mx.all(mx.stack([mx.all(mx.isfinite(p)&(p>0)) for p in params]+[mx.isfinite(value)])).item():
        raise ArithmeticError("invalid conditional update")
    net.pi,net.a,net.b,net.g = params
    return value.item()
