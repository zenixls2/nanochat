"""Selective Field prefix and first-order adjoint for the R233 layout."""
from functools import cache
import mlx.core as mx


@cache
def kernel(training=False):
    return mx.fast.metal_kernel(name="cfn_selective48_train" if training else "cfn_selective48",
        input_names=["z","clock"],
        output_names=["scale","key","theta"]+(["factor"] if training else []),source="""
        uint i=thread_position_in_grid.x, j=i%48, row=i/48;
        float angle=0.f, cost=0.f, energy=0.f;
        for(uint t=0;t<64;t++){
            uint a=(row*64+t)*288+j, b=(row*64+t)*48+j;
            float k=1.f/(1.f+exp(-z[a+48]));
            angle+=3.12f/(1.f+exp(-(z[a+96]+clock[j])));
            cost+=.5f*(k*k)*(k*k);
            float c=cost-16.f, w=k*exp(c);
            energy+=w*w;
            theta[b]=angle;
            key[b]=w;
            scale[b]=rsqrt(exp(2.f*c)+energy);
        """+("factor[b]=exp(c);" if training else "")+"""
        }
        """)


@cache
def backward():
    return mx.fast.metal_kernel(name="cfn_selective48_reverse",
        input_names=["z","clock","scale","key","factor","gs","gw","gt","gf"],
        output_names=["dz","dc"],source="""
        uint i=thread_position_in_grid.x, j=i%48, row=i/48;
        float de=0.f, cost=0.f, angle=0.f, bias=0.f;
        for(int t=63;t>=0;t--){
            uint a=(row*64+t)*288+j, b=(row*64+t)*48+j;
            float k=1.f/(1.f+exp(-z[a+48]));
            float u=1.f/(1.f+exp(-(z[a+96]+clock[j])));
            float s=scale[b], f=factor[b], w=key[b];
            float dh=-.5f*gs[b]*s*s*s;
            de+=dh;
            float dw=gw[b]+2.f*de*w;
            cost+=dw*w+2.f*dh*f*f+gf[b]*f;
            angle+=gt[b];
            float dt=3.12f*angle*u*(1.f-u);
            bias+=dt;
            dz[a]=0.f;
            dz[a+48]=(dw*f+2.f*k*k*k*cost)*k*(1.f-k);
            dz[a+96]=dt;
            dz[a+144]=0.f;
            dz[a+192]=0.f;
            dz[a+240]=0.f;
        }
        dc[i]=bias;
        """)


@mx.custom_function
def prefix(z,clock):
    n=len(z)
    assert n and z.shape==(n,64,288) and clock.shape==(4,12)
    assert z.dtype==clock.dtype==mx.float32
    return tuple(kernel(True)(inputs=[z,clock],grid=(48*n,1,1),threadgroup=(48,1,1),
                 output_shapes=[(n,64,48)]*4,output_dtypes=[mx.float32]*4))


@prefix.vjp
def adjoint(inputs,grads,outputs):
    z,clock=inputs
    n=len(z)
    s,w,_,f=outputs
    dz,dc=backward()(inputs=[z,clock,s,w,f,*grads],grid=(48*n,1,1),threadgroup=(48,1,1),
                     output_shapes=[z.shape,(n,4,12)],output_dtypes=[mx.float32]*2)
    return dz,dc.sum(0)


def fused(z,clock,start=0,end=64,*,training=False,content=False,octaves=False):
    assert 0<=start<end<=64
    n=len(z)
    assert z.shape==(n,64,288) and clock.shape in ((4,12),(6,8))
    if training or content or octaves:
        assert clock.shape==(4,12)
    assert z.dtype==clock.dtype==mx.float32
    if training:
        scale,k,t,_=prefix(z,clock)
    else:
        scale,k,t=kernel()(inputs=[z,clock],grid=(48*n,1,1),threadgroup=(48,1,1),
                           output_shapes=[(n,64,48)]*3,output_dtypes=[mx.float32]*3)
    def split(x):
        return x.reshape(n,64,clock.shape[0],-1).swapaxes(1,2)
    if octaves:
        assert not training and not content
        t=t*mx.repeat(mx.array([1.,.5,.25,.125]),12)
    q,raw_k,_,o,v=mx.split(z,[48,96,144,192],-1)
    if content:
        def rms(a):
            return a*mx.rsqrt((a*a).mean(-1,keepdims=True)+1e-5)
        dots=rms(split(q)[:,:,start:end])@rms(split(raw_k)).swapaxes(-1,-2)
        mask=mx.arange(start,end)[:,None]>=mx.arange(64)
        mass=.5*mx.softmax(mx.where(mask,dots,-float("inf")),-1)
    q=mx.softmax(split(q),-1)*split(scale)
    phi=split(t+3.14159265*mx.tanh(o))
    a=mx.concatenate([q*mx.cos(phi),q*mx.sin(phi)],-1)
    b=mx.concatenate([split(k*mx.cos(t)),split(k*mx.sin(t))],-1)
    score=a[:,:,start:end]@b.swapaxes(-1,-2)
    weights=mx.tril(score,k=start)
    if content:
        weights=weights+mass
    return (weights@split(v)).swapaxes(1,2).reshape(n,end-start,96)


def load_r236a(path,bpe):
    """Bind the exact R233 seed-107 release to its tokenizer and selective read."""
    from hashlib import sha256
    from pathlib import Path
    from .cfn_exact import unpack,prepare
    blob=Path(path).read_bytes()
    if sha256(blob).hexdigest()!="367f659157a31db49c6c02eb9708b1c56fc43b45a235c6c19f641331cf5ee1bc":
        raise ValueError("unexpected R236a CFNL2")
    if sha256(Path(bpe).read_bytes()).hexdigest()!="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0":
        raise ValueError("unexpected R236a tokenizer")
    p=unpack(blob)
    for k in ("decoder","out","other"):
        p[k]=mx.concatenate([p[k],p.pop("extra_"+k)],1)
    for s in "123":
        p["clock"+s]=mx.tile(p["clock"+s].reshape(-1),3).reshape(4,12)
    return prepare(dict(p,selective=mx.array(1.),fused48=mx.array(1.)))
