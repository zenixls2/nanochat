"""Parallel prefix SRN and tied pre-norm Transformer control."""
import mlx.core as mx
from .srn_wave import norm,ffn,keys,refine,prior,transport,fused,stem_read,_observed


def heads(p,x,transformer=False,depth=4):
    e = p["E"][x.T]
    t = mx.arange(64)
    lag = t[:,None]-t
    if transformer:
        h = e
        bias = mx.concatenate([mx.zeros((1,)),p["bias"]])[mx.clip(lag,0,23)]
        for i in range(depth+1):
            s = "2" if i else ""
            qkv = (norm(h)*p["gain"+s])@p["memory"+s]
            q,k,v = mx.split(qkv.reshape(-1,64,12,8).transpose(0,2,1,3),3,1)
            q,k = [mx.fast.rope(t,8,traditional=True,base=10000.,scale=1.,offset=0) for t in (q,k)]
            dot = (q@k.swapaxes(-1,-2))*(8**-.5)
            w = mx.softmax(mx.where(lag>=0,dot+bias,-float("inf")),-1)
            a = h+(w@v).transpose(0,2,1,3).reshape(-1,64,32)@p["read"+s]
            h = a+ffn(p,a,s)
        u = norm(h)
        r = mx.sigmoid(u@p["route"])
        mass = mx.concatenate([r,1-r],-1)
        f = mx.stack([u,u],-2)
    else:
        h = e+mx.concatenate([e[:,:1],e[:,:-1]],1)@p["lag"]
        z = norm(h)
        full = z@p["memory"]
        a = h+z+stem_read(full[...,:8],full[...,8:],lag,p["position"])@p["read"]
        h = a+ffn(p,a,"")
        ell = .5*mx.log(mx.mean(h*h,-1,keepdims=True)+1e-5)
        ell = mx.concatenate([ell,mx.zeros((*ell.shape[:-1],3))],-1)
        scale = .25*(ell-p["centers"][0])
        bias = mx.concatenate([p["position2"],p["short"]])
        rows = []
        for i in range(1,depth+1):
            z = norm(h)
            if i==1:
                proj = z@p["memory2"]
                qk = proj[...,:16]+scale@p["radius_qk"]
                anchor = keys(mx.concatenate([qk[...,8:],proj[...,16:]],-1))
                q = qk[...,:8]
            else:
                q = z@p["memory2"][:,:8]+scale@p["radius_qk"][:,:8]
            h,s,ell,scale = refine(p,i,h,z,q,anchor,bias,ell,scale)
            rows.append((h,s,scale))
        # Fewer rounds only for timing; keep the same four-slot output work.
        rows += [rows[-1]]*(4-depth)
        hs,short,bank = [mx.stack(v) for v in zip(*rows)]
        u = norm(hs)
        a = prior(p,u[0])[...,None]*transport(p,u)
        v = mx.stack([norm(short),u],-2)+(bank@p["radius_out"])[...,None,:]
        f,mass = fused(v,a)
    reps = mx.stack([f[...,0,:]@p["out"],f[...,1,:]@p["other"]],-2)
    return mass,reps@p["E"].T+p["gate"][x.T%16][...,None,:]


def loss(p,x,y,transformer,depth=4):
    mass,z = heads(p,x,transformer,depth)
    ll = _observed(z,y.T)[0]
    b = ll.max(-1,keepdims=True)
    return -(mx.log((mass*mx.exp(ll-b)).sum(-1))+b[...,0]).mean()
