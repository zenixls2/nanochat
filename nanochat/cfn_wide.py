"""CFN-R104. Untied phase fields; explicit contraction for short sequences."""
import mlx.core as mx
import numpy as np
from .cfn import norm, ffn, switch, reference, _observed
from .srn_backprop import adam_update


def initial(seed=104):
    gen=np.random.default_rng(seed)
    def w(i,j,s=1.):
        return mx.array(gen.normal(0,s/i**.5,(i,j)).astype("f"))
    p=dict(E=w(1024,96,3.2),out=mx.zeros((96,96)),other=mx.zeros((96,96)),
           route=w(96,2,.2),gate=mx.zeros((16,1024)))
    for s in "0123":
        p["glu"+s]=w(96,512)
        p["down"+s]=w(256,96,.28)
        p["lag"+s]=w(96,96,.35)
        if s=="0":
            p["near"]=w(5,96,.25)
        else:
            p["src"+s]=w(96,160,.65)
            p["read"+s]=w(96,96,.22)
            p["clock"+s]=mx.linspace(-4.,1.,16)
    return p


def read(z,bias,mode,retention=None,channel_cost=None,delayed=False,variant=None,trace=None):
    d=bias.size
    q,k,dt,offset,v=mx.split(z,[d,2*d,3*d,4*d],-1)
    if bias.ndim==2:
        b,t,_=z.shape
        heads=bias.shape[0]
        def split(a):
            return a.reshape(b,t,heads,-1).swapaxes(1,2).reshape(b*heads,t,-1)
        q,k,dt,offset,v=map(split,(q,k,dt,offset,v))
        bias=mx.broadcast_to(bias[None],(b,*bias.shape)).reshape(b*heads,1,-1)
    if variant=="forget":
        v,forget=mx.split(v,[24],-1)
    if variant=="times":
        bias=bias+mx.tile(mx.array([-2.,-1.,0.,1.]),b)[:,None,None]
    if variant=="unit":
        q=q*mx.rsqrt(mx.mean(q*q,-1,keepdims=True)+1e-5)
    if variant=="content":
        def rms(x):
            return x*mx.rsqrt(mx.mean(x*x,-1,keepdims=True)+1e-5)
        scores=rms(q)@rms(k).swapaxes(-1,-2)
        causal=mx.arange(t)[:,None]>=mx.arange(t)
        content=mx.softmax(mx.where(causal,scores,-float("inf")),-1)*.5
    k=mx.sigmoid(k)
    def previous(a):
        return mx.concatenate([mx.zeros_like(a[:,:1]),a[:,:-1]],axis=1)
    write=previous(k) if delayed else k
    if retention:
        assert z.shape[1]<=64
        cost=.5*mx.square(k*k) if retention=="selective" else mx.full(k.shape,1/32)
        if variant=="forget":
            cost=.5*mx.sigmoid(forget)**4
        if channel_cost is not None:
            assert retention=="selective" and channel_cost.shape==(16,)
            cost=mx.broadcast_to(channel_cost,k.shape)
        # A constant gauge cancels in q*k; keep |c| <= 16 for FP32 VJPs.
        c=mx.cumsum(cost,1)-(16. if retention=="selective" else 1.)
        k=write*mx.exp(c)
        q=mx.softmax(q,axis=-1)*mx.rsqrt(mx.exp(2*c)+mx.cumsum(k*k,1))
    else:
        k=write
        q=mx.softmax(q,axis=-1)*mx.rsqrt(1+mx.cumsum(k*k,1))
    theta=mx.cumsum(3.12*mx.sigmoid(dt+bias),1)
    if variant=="octaves":
        assert heads==4
        theta=theta*mx.tile(mx.array([1.,.5,.25,.125]),b)[:,None,None]
    phi=theta+3.14159265*mx.tanh(offset)
    if delayed:
        theta=previous(theta)
    if mode=="static":
        phi,theta=mx.zeros_like(phi),mx.zeros_like(theta)
    a=mx.concatenate([q*mx.cos(phi),q*mx.sin(phi)],-1)
    b=mx.concatenate([k*mx.cos(theta),k*mx.sin(theta)],-1)
    if variant=="orthogonal":
        prev=previous(v)
        coeff=(prev*v).sum(-1)/mx.maximum((prev*prev).sum(-1),1e-8)
        v=v-prev*coeff[...,None]
    if variant=="centered":
        mean_map=mx.tril(mx.ones((t,t)),k=-1)/mx.maximum(mx.arange(t)[:,None],1)
        v=v-.5*(mean_map@v)
    if variant=="residual":
        # One correction using the strictly earlier, uncorrected writes.
        prior=mx.tril(a@b.swapaxes(-1,-2),-1)
        v=v-.25*(prior@v)
    if trace is not None:
        kernel=mx.tril(a@b.swapaxes(-1,-2))
        if variant=="content":
            kernel=kernel+content
        if variant=="orthogonal":
            kernel=kernel-mx.pad(kernel[:,:,1:]*coeff[:,None,1:],[(0,0),(0,0),(0,1)])
        if variant=="centered":
            kernel=kernel-.5*(kernel@mean_map)
        trace.append(kernel-.25*(kernel@prior) if variant=="residual" else kernel)
    if mode=="scan":
        result=(a[...,None]*mx.cumsum(b[...,None]*v[:,:,None,:],axis=1)).sum(-2)
        if variant=="content":
            result=result+content@v
    elif variant=="content":
        result=(mx.tril(a@b.swapaxes(-1,-2))+content)@v
    else:
        result=mx.tril(a@b.swapaxes(-1,-2))@v
    if bias.ndim==3:
        return result.reshape(z.shape[0],heads,t,-1).swapaxes(1,2).reshape(z.shape[0],t,-1)
    return result


def coordinate_feed(x,a,b):
    gate=x@a
    v=(x*gate*mx.sigmoid(gate)).reshape(-1,2,48).swapaxes(0,1)
    return (v@b).swapaxes(0,1).reshape(x.shape)


def past_mix(z,product,scale):
    if z.shape[1]<=2:
        return z
    a=mx.tanh(z[:,:-1])
    left,right=a[:,:-1],a[:,1:]
    delta=left*right if product else .5*(left+right)
    return z+mx.pad(scale*delta,[(0,0),(2,0),(0,0)])


def route_id(x):
    a,b,c=mx.split((x[...,:3]>=0).astype(mx.int32),3,-1)
    return mx.stop_gradient((a+2*b+4*c)[...,0])


def gains(x,angle,fixed):
    theta=angle*mx.ones_like(x[...,:4]) if fixed else angle*mx.tanh(x[...,:4])
    a,b=mx.cos(theta),mx.sin(theta)
    return mx.stack([a+b,a-b],-1).reshape(*x.shape[:-1],8,1)


def fourth(a,b,scale):
    product=a*b
    return product*mx.sigmoid(a)+scale*mx.square(product)


def rotated_gate(a,wide):
    def turn(x,sign):
        v,w=x[...,::2],x[...,1::2]
        return mx.stack([v-sign*w,w+sign*v],-1).reshape(x.shape)*(.5**.5)
    def silu(x):
        return x*mx.sigmoid(x)
    b=silu(turn(a,1)) if wide else turn(silu(a),1)
    return .5*(silu(a)+turn(b,-1))


def feed(p,h,s,u):
    if "cascade" in p:
        x=norm(h)
        def half(t,j,stride=2):
            if "packed" in p:
                m=p["down"+s].shape[0]//2
                a,b=mx.split(t@p["glu"+s][:,2*m*j:2*m*(j+1)],2,-1)
                return (a*mx.sigmoid(a)*b)@p["down"+s][m*j:m*(j+1)]
            a,b=mx.split(t@p["glu"+s][:,j::stride],2,-1)
            return (a*mx.sigmoid(a)*b)@p["down"+s][j::stride]
        if "inner" in p:
            c=half(x,0,4)
            first=c+half(x+p["inner"]*c,2,4)
        else:
            first=half(x,0)
        if "couple"+s in p:
            w=p["glu"+s][:,384:] if "packed" in p else p["glu"+s][:,1::2]
            down=p["down"+s][192:] if "packed" in p else p["down"+s][1::2]
            scale=mx.tile(p["couple"+s],(1,8)).reshape(384)
            a,b=mx.split(x@w+(first@w)*scale,2,-1)
            return first+(a*mx.sigmoid(a)*b)@down
        if "gate_value" in p:
            assert "packed" in p
            g,v=p["gate_value"][0],p["gate_value"][1]
            a=(x+g*first)@p["glu"+s][:,384:576]
            b=(x+v*first)@p["glu"+s][:,576:]
            return first+(a*mx.sigmoid(a)*b)@p["down"+s][192:]
        second=half(x+p["cascade"]*first,1)
        if "product_write" in p:
            return first+second+p["product_write"]*first*second
        return first+second
    if "rotated_gate" in p or "roundtrip" in p:
        a,b=mx.split(norm(h)@p["glu"+s],2,-1)
        return (rotated_gate(a,"rotated_gate" in p)*b)@p["down"+s]
    if s=="0" and "quartic" in p:
        a,b=mx.split(norm(h)@p["glu0"],2,-1)
        return fourth(a,b,p["quartic"])@p["down0"]
    if s=="0" and ("adaptive_gain" in p or "fixed_gain" in p):
        from .srn_metal import glu
        x=norm(h)
        fixed="fixed_gain" in p
        scale=gains(x,p["fixed_gain" if fixed else "adaptive_gain"],fixed)
        y=glu(x@p["glu0"])
        return (y.reshape(*x.shape[:-1],8,48)*scale).reshape(y.shape)@p["down0"]
    if s=="0" and "routes" in p:
        from .srn_metal import glu
        x=norm(h)
        y=glu(x@p["glu0"])
        return mx.take_along_axis(y,p["routes"][route_id(x)],-1)@p["down0"]
    if "anchor" in p:
        from .srn_metal import glu
        return glu(norm(h)@p["glu"+s]+p["anchor"])@p["down"+s]
    if "past_product" in p or "past_mean" in p:
        from .srn_metal import glu
        key="past_product" if "past_product" in p else "past_mean"
        z=glu(norm(h)@p["glu"+s])
        return past_mix(z,key=="past_product",p[key])@p["down"+s]
    if "coord"+s in p:
        return coordinate_feed(norm(h),p["coord"+s],p["down"+s])
    if "lag_pairs" in p or "same_pairs" in p:
        from .srn_metal import glu
        x=norm(h)
        if "lag_pairs" in p:
            window=mx.pad(u,[(0,0),(5,0),(0,0)])
            taps=[window[:,5-i:5-i+u.shape[1]] for i in range(6)]
            scale=p["lag_pairs"]
        else:
            taps=[x]*6
            scale=p["same_pairs"]
        zero=mx.zeros_like(x)
        sides=mx.concatenate(taps[::2]+[zero]+taps[1::2]+[zero],-1)
        return glu(x@p["glu"+s]+scale*sides)@p["down"+s]
    if "up"+s in p:
        a=norm(h)@p["up"+s]
        return (a*mx.sigmoid(a))@p["down"+s]
    return ffn(p,h,s)


@mx.custom_function
def ordered_lookup(table,ids):
    return table[ids]


@ordered_lookup.vjp
def ordered_lookup_vjp(inputs,grad,output):
    table,ids=inputs
    # The incidence matrix depends only on shifted input IDs. Avoid scatter-add.
    mask=mx.arange(len(table))[:,None]==ids.reshape(1,-1)
    return mask.astype(table.dtype)@grad.reshape(-1,table.shape[1]),mx.zeros_like(ids)


def heads(p,x,mode="phase",*,embedding_delta=None,write_trace=None,local_delta=None,hidden_trace=None,ffn_delta=None,split_bias=False):
    ordered="ordered_lookup" in p
    h=ordered_lookup(p["E"],x.T) if ordered else p["E"][x.T]
    if embedding_delta is not None:
        h=h+embedding_delta
    n=norm(h)
    w=mx.pad(n,[(0,0),(6,0),(0,0)])
    h=h+w[:,5:-1]@p["lag0"]
    for i in range(5):
        h=h+w[:,i:i+len(x)]*p["near"][i]
    if "stem_gain" in p:
        h=h*p["stem_gain"]
    if hidden_trace is None:
        delta=feed(p,h,"0",n)
        h=h+(.35*norm(delta) if "branch_norm" in p else delta)
    else:
        from .srn_metal import glu
        hidden=glu(norm(h)@p["glu0"])
        hidden_trace.append(hidden)
        h=h+hidden@p["down0"]
    if local_delta is not None:
        h=h+local_delta
    if ffn_delta is not None:
        h=h+ffn_delta[0]
    local=norm(h)
    for s in ("1234" if "src4" in p else "123"):
        u=norm(h)
        retention="selective" if "selective" in p else "fixed" if "fixed" in p else None
        src=u@p["src"+s]
        if "_src_trace" in p:
            p["_src_trace"].append(src)
        if write_trace is not None:
            d=p["clock"+s].size
            write_trace.append(mx.sigmoid(src[...,d:2*d]))
        variant=next((key for key in ("forget","times","unit","residual","orthogonal","centered","content","octaves") if key in p),None)
        if mode in ("fused48","train48","local48"):
            from .cfn_phase48 import fused
            from .cfn_local48 import local as local_read
            assert retention=="selective" and variant is None and "delayed" not in p and "cost"+s not in p
            history=local_read(src,p["clock"+s]) if mode=="local48" else fused(src,p["clock"+s],training=mode=="train48")
        else:
            history=read(src,p["clock"+s],mode,retention,p.get("cost"+s),"delayed" in p,variant,
                         p.get("_read_trace"))
        if "_history_delta" in p:
            history=history+p["_history_delta"][int(s)-1]
        prev=mx.pad(u[:,:-1],[(0,0),(1,0),(0,0)])
        if "bilateral" in p or "left" in p:
            scale=p["bilateral"] if "bilateral" in p else p["left"]
            history=history*(1+scale*mx.tanh(prev))
            b=1+scale*mx.tanh(u)
            out=(history@p["read"+s])*b if "bilateral" in p else (history*b)@p["read"+s]
        else:
            out=history@p["read"+s]
        if "phase_norm" in p:
            out=.35*norm(out)
        if "serial_lag" in p:
            h=h+.25*norm(out)
            prev=mx.pad(norm(h[:,:-1]),[(0,0),(1,0),(0,0)])
            h=h+.25*norm(prev@p["lag"+s])
        else:
            lag=prev@p["lag"+s]
            h=h+.35*norm(lag+out) if "branch_norm" in p else h+lag+out
        delta=feed(p,h,s,u)
        h=h+(.35*norm(delta) if "branch_norm" in p else delta)
        if ffn_delta is not None:
            h=h+ffn_delta[int(s)]
    f=norm(h)
    ab=.0001+.9998*mx.sigmoid(f@p["route"])
    query=mx.stack([local@p["out"],f@p["other"]],-2)
    z=query@p.get("decoder",p["E"]).T
    if "tail_mask" in p:
        d=(query*mx.array([1.,-1.]*48))@p["E"].T
        z=z+.5*(mx.logaddexp(d,-d)-.6931471805599453)*p["tail_mask"]
    if "context_bias" in p:
        features=mx.concatenate([mx.ones_like(local[...,:1]),local[...,:15]],-1)
        bias=(features*.25)@p["gate"]
    elif "local_gate" in p:
        pooled=local.reshape(*local.shape[:2],6,16).sum(2)*(96**-.5)
        bias=(pooled@p["local_gate"])@p["gate"]
    else:
        bias=ordered_lookup(p["gate"],x.T%16) if ordered else p["gate"][x.T%16]
    if split_bias:
        return ab,z,bias
    return ab,z+bias[...,None,:]


def predict(p,x,mode="phase",*,embedding_delta=None):
    ab,z=heads(p,x,mode,embedding_delta=embedding_delta)
    zz=z[:,:-1]
    ll=mx.take_along_axis(zz,x[1:].T[...,None,None],-1)[...,0]-mx.logsumexp(zz,-1)
    packed=mx.concatenate([ab,mx.pad(ll,[(0,0),(0,1),(0,0)])],-1)
    r=reference(packed) if mode=="scan" else switch(packed)[0]
    pr=mx.softmax(z,-1)
    return (1-r[...,None])*pr[:,:,0]+r[...,None]*pr[:,:,1]


def loss(p,x,y,*,local_delta=None,hidden_trace=None,ffn_delta=None):
    ab,z=heads(p,x,local_delta=local_delta,hidden_trace=hidden_trace,ffn_delta=ffn_delta)
    ll=_observed(z,y.T)[0]
    r=switch(mx.concatenate([ab,ll],-1))[0]
    return -mx.logaddexp(mx.log(1-r)+ll[...,0],mx.log(r)+ll[...,1]).mean()


class Trainer:
    def __init__(self):
        self.params=initial()
        self.m={k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v=self.m.copy()

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=mx.value_and_grad(loss)(p,x,y)
            return l,*adam_update(p,m,v,g,.28*lr,c1,c2)
        return step
