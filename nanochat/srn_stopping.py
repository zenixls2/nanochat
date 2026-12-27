"""Causal chunk exits. fit() receives calibration data only; forward() never sees labels."""
import mlx.core as mx
import numpy as np
from .srn_exits import layers, project, commit, norm, logprob


def features(h,diff,idx):
    # Only the first shifted input. Never reduce across the chunk/time dimension.
    a,b = h[:,0],diff[:,0]
    return mx.concatenate([mx.ones_like(a[:,:1]),norm(a),norm(b),
                           mx.log1p(mx.mean(a*a,-1,keepdims=True)),
                           mx.log1p(mx.mean(b*b,-1,keepdims=True)),
                           mx.full((len(a),1),float(idx))],-1)


def examples(p,x,y,ds):
    state = None
    inputs,targets = [],[]
    for c,t in enumerate(range(0,len(x),16)):
        ids = x[t:t+16]
        fs,ls = [],[]
        for h,diff,slots,tail in layers(p,ids,state,4):
            fs.append(features(h,diff,c))
            r,z = project(p,ids,h,diff)
            ls.append(-logprob(r,z,y[t:t+16]).mean(-1)/np.log(2.).item())
        state = commit(state,slots,tail,ds[c])
        inputs.append(mx.stack(fs,1))
        targets.append(mx.stack(ls,1))
    return mx.concatenate(inputs),mx.concatenate(targets)


def fit(x,y,price):
    """Backward fitted stopping, per extra round price in bits/token."""
    w = []
    future = y[:,3]
    for j in (2,1,0):
        a = x[:,j].astype("float64")
        reg = np.eye(a.shape[1])*100.
        reg[0,0] = 0
        coef = np.linalg.solve(a.T@a+reg,a.T@(y[:,j]-future))
        future = np.where(a@coef>price,future+price,y[:,j])
        coef[0] -= price
        w.append(coef)
    return np.stack(w[::-1]).astype("float32")


def forward(p,x,policy,*,resident=False):
    """policy = fixed integer or [3,F] learned continuation margins."""
    state = None
    routes,logits,chosen = [],[],[]
    for c,t in enumerate(range(0,len(x),16)):
        ids = x[t:t+16]
        fixed = isinstance(policy,int)
        limit = policy if fixed else 4
        d = mx.full((x.shape[1],),limit,dtype=mx.int32)
        for j,(h,diff,slots,tail) in enumerate(layers(p,ids,state,limit),1):
            if j==1:
                take,correction = h,diff
            else:
                live = (d>=j)[:,None,None]
                take,correction = mx.where(live,h,take),mx.where(live,diff,correction)
            if not fixed and j<4:
                margin = features(h,diff,c)@policy[j-1]
                d = mx.where((d>j)&(margin<=0),j,d)
                if not resident and x.shape[1]==1 and d.item()==j:
                    break
        state = commit(state,slots,tail,d)
        r,z = project(p,ids,take,correction)
        routes.append(r)
        logits.append(z)
        chosen.append(d)
    return mx.concatenate(routes,1),mx.concatenate(logits,1),mx.stack(chosen)
