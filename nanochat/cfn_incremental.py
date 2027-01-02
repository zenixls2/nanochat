"""R115 FP32 incremental inference with a moving phase origin."""
import mlx.core as mx
from .cfn import norm, ffn


def reset(batch):
    def zeros(*shape):
        return mx.zeros((batch,*shape),dtype=mx.float32)
    return (zeros(6,96), zeros(1024),
            *((zeros(96),zeros(16),zeros(16,96),zeros(16,96)) for _ in range(3)))


def step(p,ids,state):
    """Consume one input per row using already expanded Walsh weights."""
    tail,log_odds,*layers=state
    h=p["E"][ids]
    n=norm(h)
    h=h+tail[:,5]@p["lag0"]+(tail[:,:5]*p["near"]).sum(1)
    tail=mx.concatenate([tail[:,1:],n[:,None]],1)
    h=h+ffn(p,h,"0")
    local=norm(h)
    carry=[]
    for s,(lag,power,re,im) in zip("123",layers,strict=True):
        u=norm(h)
        q,k,dt,off,v=mx.split(u@p["src"+s],[16,32,48,64],-1)
        k=mx.sigmoid(k)
        power=power+k*k
        q=mx.softmax(q,-1)*mx.rsqrt(1+power)
        # Rotate old writes by -dt. The new write has relative phase zero.
        angle=3.12*mx.sigmoid(dt+p["clock"+s])
        c,d=mx.cos(angle)[...,None],mx.sin(angle)[...,None]
        re,im=c*re+d*im+k[...,None]*v[:,None,:],c*im-d*re
        off=3.14159265*mx.tanh(off)
        history=((q*mx.cos(off))[...,None]*re+(q*mx.sin(off))[...,None]*im).sum(1)
        carry.append((u,power,re,im))
        h=h+lag@p["lag"+s]+history@p["read"+s]
        h=h+ffn(p,h,s)
    f=norm(h)
    a,b=mx.split(.0001+.9998*mx.sigmoid(f@p["route"]),2,-1)
    post=mx.sigmoid(mx.take_along_axis(log_odds,ids[:,None],-1))
    r=(1-post)*a+post*(1-b)
    z=mx.stack([local@p["out"],f@p["other"]],1)@p.get("decoder",p["E"]).T+p["gate"][ids%16][:,None,:]
    logs=z-mx.logsumexp(z,-1,keepdims=True)
    # Store possible posterior logits; only the next observed input selects one.
    odds=(mx.log(r)-mx.log1p(-r))+(logs[:,1]-logs[:,0])
    return (1-r)*mx.exp(logs[:,0])+r*mx.exp(logs[:,1]),(tail,odds,*carry)
