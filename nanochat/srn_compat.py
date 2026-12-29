"""R98: probability routing, standard Transformer value path, strict LastKV."""
from functools import cache
import mlx.core as mx
from .srn_jointkv import split,merge,rotate,norm,ffn,_observed


@cache
def kernel():
    return mx.fast.metal_kernel(name="r98_compat",input_names=["s","u"],
        output_names=["w"],source="""
        uint row=threadgroup_position_in_grid.x, i=thread_position_in_threadgroup.x;
        uint a=row*N+i;
        float x=i<N ? s[a]+log(1.f+u[a]) : -INFINITY;
        float y=i+32<N ? s[a+32]+log(1.f+u[a+32]) : -INFINITY;
        float hi=simd_max(max(x,y));
        x=exp(x-hi); y=exp(y-hi);
        float z=1.f/simd_sum(x+y);
        if(i<N) w[a]=x*z;
        if(i+32<N) w[a+32]=y*z;
        """)


@mx.custom_function
def fused(s,u):
    n = s.shape[-1]
    assert n<=64 and s.shape==u.shape and s.dtype==u.dtype==mx.float32
    return kernel()(inputs=[s,u],template=[("N",n)],grid=(s.size//n*32,1,1),
                    threadgroup=(32,1,1),output_shapes=[s.shape],output_dtypes=[s.dtype])[0]


@fused.vjp
def backward(inputs,g,w):
    _,u = inputs
    ds = w*(g-(g*w).sum(-1,keepdims=True))
    return ds,ds/(1+u)


def independent(b):
    x,y = b[...,2]+b[...,3],b[...,1]+b[...,3]
    return mx.stack([(1-x)*(1-y),(1-x)*y,x*(1-y),x*y],-1)


def forward(p,x,mode="metal",trace=None,*,audit="base",transitions=None,cache_state=None):
    assert mode in ("metal","ref","product","uniform")
    assert audit in ("base","read","carry","both","last","skip")
    history = None
    rows = []
    delta = mx.exp(mx.tanh(p["compat"]))-1
    for t in range(0,len(x),16):
        h = p["E"][x[t:t+16].T]
        stem = getattr(cache_state,"stem",None)
        if stem is None:
            b = mx.softmax(norm(h)@p["init_b"],-1)
        else:
            assert len(x)<=64 and mode=="metal" and audit=="base"
            b,initial,r0 = (a[x[t:t+16].T] for a in stem)
        if mode=="product":
            b = independent(b)
        if cache_state is not None:
            assert audit=="base" and mode in ("metal","ref")
            history,old = cache_state.restore(p,t)
        if history is not None:
            if cache_state is None or old is None:
                old = mx.softmax(norm(merge(history[0]))@p["decoder"],-1)
            if mode=="uniform":
                old = mx.full(old.shape,.25)
            if mode=="product":
                old = independent(old)
        lag = mx.arange(t,t+16)[:,None]-mx.arange(t+16)
        bias = mx.concatenate([mx.zeros((1,)),p["bias"]])[mx.clip(lag,0,23)]
        mask = mx.where(lag>=0,bias,-float("inf"))
        for i in range(5):
            s = "2" if i else ""
            r = r0 if i==0 and stem is not None else norm(h)*p["gain"+s]
            q,k,v = mx.split(initial if i==0 and stem is not None else r@p["memory"+s],3,-1)
            q,k,v = rotate(split(q),t),rotate(split(k),t),split(v)
            if i==4 and cache_state is not None:
                cache_state.commit(p,t,h,b,k,v)
            query = independent(b) if i==3 and audit in ("read","both") else b
            kh,vh,c = k,v,query
            if history is not None:
                kh = mx.concatenate([history[0],k],2)
                vh = mx.concatenate([history[1],v],2)
                c = mx.concatenate([old,query],1)
            logits = (q@kh.swapaxes(-1,-2))*(8**-.5)+mask
            u = (query[:,None]@delta)@c[:,None].swapaxes(-1,-2)
            w = fused(logits,u) if mode=="metal" else mx.softmax(logits+mx.log1p(u),-1)
            o = merge(w@vh)@p["read"+s]
            a = h+o
            h = a+ffn(p,a,s)
            if trace is not None:
                trace.append((b,c,w))
            if i<4:
                z = (mx.concatenate([r,o],-1)@p["latent"])@p["edges"]
                T = mx.softmax(z.reshape(*b.shape,4)+p["bias_b"],-1)
                if transitions is not None:
                    transitions.append((b,T,h))
                if i==3 and audit in ("carry","both"):
                    b = independent(b)
                if not (i==3 and audit=="skip"):
                    b = (b[...,None,:]@T)[...,0,:]
                if i==3 and audit=="last":
                    b = independent(b)
                if mode=="product":
                    b = independent(b)
        history = (kh,vh) if cache_state is None else None
        rows.append(h)
    h = norm(mx.concatenate(rows,1))
    r = mx.sigmoid(h@p["route"])
    out = mx.stack([h@p["out"],h@p["other"]],-2)
    return mx.concatenate([r,1-r],-1),out@p["E"].T+p["gate"][x.T%16][...,None,:]


def probabilities(p,x,mode="metal",trace=None):
    mass,z = forward(p,x,mode,trace)
    return (mass[...,None]*mx.softmax(z,-1)).sum(-2)


def loss(p,x,y):
    mass,z = forward(p,x)
    ll = _observed(z,y.T)[0]
    base = ll.max(-1,keepdims=True)
    return -(mx.log((mass*mx.exp(ll-base)).sum(-1))+base[...,0]).mean()
