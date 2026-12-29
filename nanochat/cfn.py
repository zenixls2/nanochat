"""CFN R103. Untied suffix and phase blocks, causal two-mode filter."""
from functools import cache
import mlx.core as mx
from .srn_wave import norm, ffn, _observed


@cache
def kernel(length, reverse):
    setup = f"""
        constexpr int T={length};
        int base=thread_position_in_grid.x*T;
        float u=.5f;
    """
    if not reverse:
        return mx.fast.metal_kernel(name=f"cfn_prior_{length}",input_names=["z"],
            output_names=["r","post"],source=setup+"""
            for(int t=0;t<T;t++){
                int i=base+t;
                float a=z[4*i], b=z[4*i+1];
                float p=fma(1.f-u,a,u*(1.f-b));
                r[i]=p;
                float d=log(p)-log(1.f-p)+(z[4*i+3]-z[4*i+2]);
                u=1.f/(1.f+exp(-d));
                post[i]=u;
            }""")
    return mx.fast.metal_kernel(name=f"cfn_adj_{length}",input_names=["z","r","post","gr","gp"],
        output_names=["dz"],source=setup+"""
        float g=0.f;
        for(int t=T-1;t>=0;t--){
            int i=base+t;
            float p=r[i], h=post[i], prev=t?post[i-1]:.5f;
            float w=(g+gp[i])*h*(1.f-h);
            float d=gr[i]+w/(p*(1.f-p));
            dz[4*i]=d*(1.f-prev);
            dz[4*i+1]=-d*prev;
            dz[4*i+2]=-w;
            dz[4*i+3]=w;
            g=d*(1.f-z[4*i]-z[4*i+1]);
        }""")


@mx.custom_function
def switch(z):
    b,t,d=z.shape
    assert d==4 and z.dtype==mx.float32
    return tuple(kernel(t,False)(inputs=[z],grid=(b,1,1),threadgroup=(min(b,32),1,1),
                 output_shapes=[(b,t)]*2,output_dtypes=[mx.float32]*2))


@switch.vjp
def adj(z,grads,outputs):
    b,t,_=z.shape
    return kernel(t,True)(inputs=[z,*outputs,*grads],grid=(b,1,1),threadgroup=(min(b,32),1,1),
                          output_shapes=[z.shape],output_dtypes=[mx.float32])[0]


def reference(z):
    u=mx.full((len(z),),.5)
    priors=[]
    for t in range(z.shape[1]):
        a,b,n,f=mx.split(z[:,t],4,-1)
        r=(1-u)*a[:,0]+u*(1-b[:,0])
        priors.append(r)
        u=mx.sigmoid(mx.log(r)-mx.log(1-r)+(f-n)[:,0])
    return mx.stack(priors,1)


def field(z,mode):
    q,k,dt,offset,v=mx.split(z,[4,8,12,16],-1)
    q,k=mx.softmax(q,-1),mx.sigmoid(k)
    phase=mx.cumsum(.01+3.12*mx.sigmoid(dt),axis=1)
    address=phase+3.14159265*mx.tanh(offset)
    if mode=="static":
        phase,address=mx.zeros_like(phase),mx.zeros_like(address)
    q=q*mx.rsqrt(1+mx.cumsum(k*k,axis=1))
    if mode=="dense":
        w=(q[:,:,None,:]*k[:,None,:,:]*mx.cos(address[:,:,None,:]-phase[:,None,:,:])).sum(-1)
        return mx.tril(w)@v
    def read(f):
        acc=mx.cumsum((k*f(phase))[...,None]*v[:,:,None,:],axis=1)
        return ((q*f(address))[...,None]*acc).sum(-2)
    return read(mx.cos)+read(mx.sin)


def heads(p,x,mode="phase"):
    h=p["E"][x.T]
    t=h.shape[1]
    v=(norm(h)*p["gain"])@p["memory"]
    window=mx.pad(v,[(0,0),(6,0),(0,0)])
    local=v+window[:,5:5+t]@p["lag"]
    for j in range(5):
        local=local+window[:,j:j+t]*p["near"][j]
    h=h+local@p["read"]
    h=h+ffn(p,h,"")
    n=norm(h)
    z=(n*p["gain2"])@p["memory2"]
    f=h+field(z,mode)@p["read2"]
    f=norm(f+ffn(p,f,"2"))
    ab=.0001+.9998*mx.sigmoid(mx.concatenate([n@p["route"],f@p["leave"]],-1))
    logits=mx.stack([n@p["out"],f@p["other"]],-2)@p["E"].T
    return ab,logits+p["gate"][x.T%16][...,None,:]


def predict(p,x,mode="phase"):
    ab,z=heads(p,x,mode)
    # Only prior observations from x, never the unknown token at this position.
    ids=x[1:].T
    logits=z[:,:-1]
    ll=mx.take_along_axis(logits,ids[...,None,None],-1)[...,0]-mx.logsumexp(logits,-1)
    packed=mx.concatenate([ab,mx.pad(ll,[(0,0),(0,1),(0,0)])],-1)
    r=reference(packed) if mode=="dense" else switch(packed)[0]
    if mode in ("ngram","field"):
        r=mx.full(r.shape,float(mode=="field"))
    pr=mx.softmax(z,-1)
    return (1-r[...,None])*pr[:,:,0]+r[...,None]*pr[:,:,1],r


def loss(p,x,y):
    ab,z=heads(p,x)
    ll=_observed(z,y.T)[0]
    r=switch(mx.concatenate([ab,ll],-1))[0]
    return -mx.logaddexp(mx.log(1-r)+ll[...,0],mx.log(r)+ll[...,1]).mean()
