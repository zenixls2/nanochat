"""Rebase the phase origin after each chunk; carry both experts when forced."""
import mlx.core as mx
from .cfn import norm,ffn,switch


def stream(p,ids,state=None,mode="auto"):
    """ids[B,T] includes the shifted input; return next-token distributions."""
    assert mode in ("auto","field","ngram") and ids.shape[1]>0
    h=p["E"][ids]
    v=(norm(h)*p["gain"])@p["memory"]
    b,t,_=v.shape
    if state is None:
        tail=mx.zeros((b,6,32))
        re=im=mx.zeros((b,1,4,32))
        power=mx.zeros((b,1,4))
        post=mx.full((b,1),.5)
    else:
        tail,re,im,power,prior,last,normalizer=state
        # Common vocabulary bias cancels in the log likelihood ratio.
        ll=(last*p["E"][ids[:,:1]]).sum(-1)-normalizer
        post=mx.sigmoid(mx.log(prior)-mx.log(1-prior)+ll[:,1:]-ll[:,:1])
    w=mx.concatenate([tail,v],1)
    local=v+w[:,5:5+t]@p["lag"]
    for j in range(5):
        local=local+w[:,j:j+t]*p["near"][j]
    h=h+local@p["read"]
    h=h+ffn(p,h,"")
    n=norm(h)
    q,k,dt,offset,value=mx.split((n*p["gain2"])@p["memory2"],[4,8,12,16],-1)
    k=mx.sigmoid(k)
    theta=mx.cumsum(.01+3.12*mx.sigmoid(dt),1)
    angle=theta+3.14159265*mx.tanh(offset)
    power=power+mx.cumsum(k*k,1)
    q=mx.softmax(q,-1)*mx.rsqrt(1+power)
    write=k[...,None]*value[:,:,None,:]
    re=re+mx.cumsum(mx.cos(theta)[...,None]*write,1)
    im=im+mx.cumsum(mx.sin(theta)[...,None]*write,1)
    obs=((q*mx.cos(angle))[...,None]*re+(q*mx.sin(angle))[...,None]*im).sum(-2)
    f=h+obs@p["read2"]
    f=norm(f+ffn(p,f,"2"))
    ab=.0001+.9998*mx.sigmoid(mx.concatenate([n@p["route"],f@p["leave"]],-1))
    first=(1-post)*ab[:,0,:1]+post*(1-ab[:,0,1:])
    ab=mx.concatenate([mx.stack([first,1-first],-1),ab[:,1:]],1)
    vectors=mx.stack([n@p["out"],f@p["other"]],-2)
    z=vectors@p["E"].T+p["gate"][ids%16][...,None,:]
    normalizer=mx.logsumexp(z,-1)
    logs=z-normalizer[...,None]
    following=mx.concatenate([ids[:,1:],ids[:,:1]],1)
    ll=mx.take_along_axis(logs,following[...,None,None],-1)[...,0]
    r=switch(mx.concatenate([ab,ll],-1))[0]
    c,s=mx.cos(theta[:,-1:])[...,None],mx.sin(theta[:,-1:])[...,None]
    a,d=re[:,-1:],im[:,-1:]
    carry=tuple(mx.contiguous(t) for t in
                (w[:,-6:],c*a+s*d,c*d-s*a,power[:,-1:],r[:,-1:],vectors[:,-1],normalizer[:,-1]))
    if mode!="auto":
        r=mx.full(r.shape,float(mode=="field"))
    pr=mx.exp(logs)
    return (1-r[...,None])*pr[:,:,0]+r[...,None]*pr[:,:,1],carry
