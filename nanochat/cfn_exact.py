"""R212 deployment candidates. Keep the original dense path as the reference."""
from functools import cache
import hashlib
import json
from pathlib import Path
import struct
import zlib
import numpy as np
import mlx.core as mx
from .cfn import norm,ffn,switch
from .cfn_wide import loss,adam_update,heads
from .cfn_grouped import rate


def archive(p):
    """One stream, with per-tensor modal exponent centering modulo 256."""
    layout=[]
    data=[]
    for k in sorted(p):
        v=np.asarray(p[k])
        assert v.dtype==np.float32 and v.size%8==0
        bits=v.ravel().view("<u4")
        e=(bits>>23).astype("u1")
        center=int(np.bincount(e).argmax())
        layout.append([k,list(v.shape),center])
        data.append((bits,e-center))
    bits=np.concatenate([a for a,b in data])
    e=np.concatenate([b for a,b in data])
    meta=json.dumps(layout,separators=(",",":")).encode()
    # Keep sign and mantissa, compress adjacent exponent symbols in pairs.
    pairs=e[::2].astype("i")*256+e[1::2]
    freq=np.bincount(pairs,minlength=65536)
    order=np.argsort(-freq,kind="stable")
    ranks=np.argsort(order)[pairs]
    table=order[:255].astype("<u2").tobytes()
    codes=np.minimum(ranks,255).astype("u1").tobytes()
    extras=pairs[ranks>=255].astype("<u2").tobytes()
    candidates=[zlib.compress(e,9),table+zlib.compress(codes+extras,9)]
    method=int(len(candidates[1])<len(candidates[0]))
    body=(b"CFNL2"+struct.pack("<IB",len(meta),method)+meta+
          bits.astype("<u2").tobytes()+(((bits>>16)&127)|((bits>>24)&128)).astype("u1").tobytes()
          +candidates[method])
    return hashlib.sha256(body).digest()+body


@cache
def restore_kernel():
    return mx.fast.metal_kernel(name="exact_weights",input_names=["lo","hi","e","center"],
        output_names=["y"],source="""
        uint i=thread_position_in_grid.x;
        uint h=hi[i];
        uint bits=uint(lo[i])|((h&127u)<<16)|((h&128u)<<24)|
            (((uint(e[i])+uint(center[i/8]))&255u)<<23);
        y[i]=as_type<float>(bits);
        """)


def unpack(blob):
    b=memoryview(blob)[32:]
    if hashlib.sha256(b).digest()!=blob[:32] or b[:5]!=b"CFNL2":
        raise ValueError("bad CFNL2")
    size,method=struct.unpack_from("<IB",b,5)
    layout=json.loads(bytes(b[10:10+size]))
    counts=[int(np.prod(s)) for _,s,_ in layout]
    n=sum(counts)
    if n!=785104 or any(c<=0 or c%8 for c in counts) or method>1:
        raise ValueError("wrong R212 layout")
    b=b[10+size:]
    tail=b[3*n:]
    d=zlib.decompressobj()
    raw=d.decompress(tail[510*method:],2*n)
    if not d.eof or d.unused_data:
        raise ValueError("broken exponent stream")
    if method:
        code=np.frombuffer(raw,"u1",n//2)
        pairs=np.empty(n//2,"<u2")
        mask=code==255
        pairs[mask]=np.frombuffer(raw,"<u2",offset=n//2)
        pairs[~mask]=np.frombuffer(tail,"<u2",255)[code[~mask]]
        raw=pairs.byteswap().tobytes()
    if len(raw)!=n:
        raise ValueError("wrong exponent count")
    center=np.repeat(np.array([c for _,_,c in layout],"u1"),np.array(counts)//8)
    inputs=[mx.array(x) for x in (np.frombuffer(b,"<u2",n),np.frombuffer(b,"u1",n,2*n),
                                  np.frombuffer(raw,"u1"),center)]
    y=restore_kernel()(inputs=inputs,grid=(n,1,1),threadgroup=(256,1,1),
                       output_shapes=[(n,)],output_dtypes=[mx.float32])[0]
    p={}
    i=0
    for (k,s,_),count in zip(layout,counts,strict=True):
        p[k]=y[i:i+count].reshape(s)
        i+=count
    return p


def prepare(p):
    n=norm(p["E"])
    return dict(p,normalized=n,lookup=n@p["lag0"])


def load(path):
    """Return inference weights and lag tables without an NPZ or training code."""
    p=unpack(Path(path).read_bytes())
    if p["src1"].shape!=(96,160):
        raise ValueError("expected R212 layout; use the architecture-specific loader")
    for k in ("decoder","out","other"):
        p[k]=mx.concatenate([p[k],p.pop("extra_"+k)],1)
    return prepare(p)


def local(p,x):
    ids=x.T
    n=p["normalized"][ids]
    w=mx.pad(n,[(0,0),(6,0),(0,0)])
    h=p["E"][ids]+mx.pad(p["lookup"][ids[:,:-1]],[(0,0),(1,0),(0,0)])
    for j in range(5):
        h=h+w[:,j:j+64]*p["near"][j]
    return h


def field(z,bias,start,last):
    q,k,dt,offset,v=mx.split(z,[16,32,48,64],-1)
    k=mx.sigmoid(k)
    q=mx.softmax(q,-1)*mx.rsqrt(1+mx.cumsum(k*k,1))
    theta=mx.cumsum(3.12*mx.sigmoid(dt+bias),1)
    phi=theta+3.14159265*mx.tanh(offset)
    a=mx.concatenate([q*mx.cos(phi),q*mx.sin(phi)],-1)
    b=mx.concatenate([k*mx.cos(theta),k*mx.sin(theta)],-1)
    w=a[:,start:last]@b.swapaxes(-1,-2)
    return mx.tril(w,k=start)@v


def distribution(ab,z,x,start=0,end=64):
    zz=z[:,:-1]
    ll=mx.take_along_axis(zz,x[1:].T[...,None,None],-1)[...,0]-mx.logsumexp(zz,-1)
    r=switch(mx.concatenate([ab,mx.pad(ll,[(0,0),(0,1),(0,0)])],-1))[0]
    r=r[:,start:end]
    pr=mx.softmax(z[:,start:end],-1)
    return (1-r[...,None])*pr[:,:,0]+r[...,None]*pr[:,:,1]


def block_ffn(p,h,s):
    from .srn_metal import glu
    a=glu(norm(h)@p["glu"+s])
    # Keep the original row count on small batches to avoid a split-K reduction.
    m=h.shape[1]
    if m<64 and h.shape[0]<32:
        a=mx.pad(a,[(0,0),(0,64-m),(0,0)])
    delta=(a@p["down"+s])[:,:m]
    return .35*norm(delta) if "branch_norm" in p else delta


def tile(p,x,state,start,end,short=True):
    """Recompute only the active tile. Earlier tiles must be immutable."""
    def replace(i,y):
        if not start:
            return mx.pad(y,[(0,0),(0,64-end)]+[(0,0)]*(y.ndim-2))
        return mx.concatenate([state[i][:,:start],y,state[i][:,end:]],1)
    h=local(p,x)[:,start:end]
    if "stem_gain" in p:
        h=h*p["stem_gain"]
    h=h+block_ffn(p,h,"0")
    first=norm(h)
    u=first
    carry=[]
    for s in ("1234" if "src4" in p else "123"):
        src=replace(len(carry)+1,u@p["src"+s])
        if "fused48" in p:
            from .cfn_phase48 import fused
            y=fused(src,p["clock"+s],start,end,content="content" in p,octaves="octaves" in p)
        else:
            y=field(src,p["clock"+s],start,end) if short else field(src,p["clock"+s],0,64)[:,start:end]
        out=y@p["read"+s]
        if "serial_lag" in p:
            h=h+.25*norm(out)
            u=norm(h)
        all_u=replace(len(carry),u)
        carry.extend([all_u,src])
        prev=mx.pad(all_u[:,:-1],[(0,0),(1,0),(0,0)])[:,start:end]
        lag=prev@p["lag"+s]
        if "serial_lag" in p:
            h=h+.25*norm(lag)
        else:
            h=h+.35*norm(lag+out) if "branch_norm" in p else h+lag+out
        h=h+block_ffn(p,h,s)
        u=norm(h)
    ab=replace(len(carry),.0001+.9998*mx.sigmoid(u@p["route"]))
    query=mx.stack([first@p["out"],u@p["other"]],-2)
    if "context_bias" in p:
        bias=.25*(p["gate"][0]+first[...,:15]@p["gate"][1:])
    else:
        bias=p["gate"][x.T[:,start:end]%16]
    z=replace(len(carry)+1,query@p["decoder"].T+bias[...,None,:])
    return distribution(ab,z,x,start,end),(*carry,ab,z)


@cache
def advance(start,width):
    @mx.compile
    def run(p,x,state,t):
        pr,carry=tile(p,x[:,None],state,start,start+width)
        token=pr[0,t-start].argmax().astype(mx.int32)
        return mx.where(mx.arange(64)==t+1,token,x),carry
    return run


def greedy(p,prefix,count,width=16):
    if not prefix or count<0 or len(prefix)+count>64 or width not in (16,32,64):
        raise ValueError("one 64-token context required")
    if any(not isinstance(i,int) or not 0<=i<1024 for i in prefix):
        raise ValueError("invalid token ID")
    x=mx.array(prefix+[0]*(64-len(prefix)),mx.int32)
    state=()
    first=len(prefix)-1
    for start in range(0,first//width*width,width):
        _,state=tile(p,x[:,None],state,start,start+width)
    for t in range(first,first+count):
        start=t//width*width
        x,state=advance(start,width)(p,x,() if not start else state,mx.array(t))
        mx.async_eval(x,state)
    return x[:len(prefix)+count].tolist()


def optimizer(template,lr_scale=None):
    """Use contiguous Adam state while differentiating the original split layout."""
    keys=tuple(template)
    cuts=np.cumsum([template[k].size for k in keys])[:-1].tolist()
    def flat(p):
        return mx.concatenate([p[k].reshape(-1) for k in keys])
    def view(t):
        return {k:a.reshape(template[k].shape) for k,a in zip(keys,mx.split(t,cuts))}
    @mx.compile
    def step(p,m,v,g,lr,c1,c2):
        step_size=rate(lr,True)
        if lr_scale is not None:
            step_size=step_size*lr_scale
        new,first,second=adam_update({"q":flat(p)},{"q":m},{"q":v},{"q":flat(g)},step_size,c1,c2)
        return view(new["q"]),first["q"],second["q"]
    return step,flat,view


@cache
def _biased():
    # Same lane order, 32 FP32 partials and simd reductions as srn_mix_fast.
    return mx.fast.metal_kernel(name="observed_bias",input_names=["z","bias","ids"],
        output_names=["ll","delta"],source="""
        uint row=threadgroup_position_in_grid.x,lane=thread_position_in_threadgroup.x;
        uint start=1024*row, off=1024*(row>>1), y=ids[row>>1];
        float a[32],hi=-INFINITY,t=0.f;
        for(uint j=0;j<32;j++){
            uint v=32*j+lane;
            a[j]=z[start+v]+bias[off+v];
            hi=max(hi,a[j]);
        }
        hi=simd_max(hi);
        for(uint j=0;j<32;j++){
            a[j]=exp(a[j]-hi);
            t+=a[j];
        }
        t=simd_sum(t);
        if(!lane) ll[row]=((z[start+y]+bias[off+y])-hi)-log(t);
        for(uint j=0;j<32;j++){
            uint v=32*j+lane;
            delta[start+v]=float(v==y)-a[j]/t;
        }
        """)


@mx.custom_function
def biased(z,bias,ids):
    assert z.shape==(*ids.shape,2,1024) and bias.shape==(*ids.shape,1024)
    assert z.dtype==bias.dtype==mx.float32 and ids.dtype==mx.int32
    return tuple(_biased()(inputs=[z,bias,ids],grid=(64*ids.size,1,1),threadgroup=(32,1,1),
        output_shapes=[z.shape[:-1],z.shape],output_dtypes=[z.dtype,z.dtype]))


@biased.vjp
def biased_adjoint(inputs,grads,outputs):
    dz=grads[0][...,None]*outputs[1]
    return dz,dz.sum(-2),mx.zeros_like(inputs[2])


def objective(p,x,y,mode="phase"):
    ab,z,bias=heads(p,x,mode,split_bias=True)
    ll=biased(z,bias,y.T)[0]
    r=switch(mx.concatenate([ab,ll],-1))[0]
    return -mx.logaddexp(mx.log(1-r)+ll[...,0],mx.log(r)+ll[...,1]).mean()


class PackedAdam:
    """R212 training with the original split projections and flat GPU moments."""
    def __init__(self):
        from scripts.cfn212_full import setup
        self.params,self.unpack=setup()
        self.update,self.flat,self.view=optimizer(self.params)
        self.m=mx.zeros((sum(x.size for x in self.params.values()),))
        self.v=self.m

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=mx.value_and_grad(lambda w:objective(self.unpack(w),x,y))(p)
            return l,*self.update(p,m,v,g,lr,c1,c2)
        return step


@cache
def _fused():
    # One threadgroup per token. Preserve the GPU's SiLU expression.
    return mx.fast.metal_kernel(name="exact_ffn_probe",input_names=["x","w","d"],
        output_names=["y"],source="""
        threadgroup float hidden[384];
        uint t=threadgroup_position_in_grid.x;
        uint j=thread_index_in_threadgroup;
        float a=0.f,b=0.f;
        for(uint i=0;i<96;i++){
            float v=x[t*96+i];
            a=fma(v,w[i*768+j],a);
            b=fma(v,w[i*768+j+384],b);
        }
        hidden[j]=(a*(1.f/(1.f+exp(-a))))*b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(j<96){
            float s=0.f;
            for(uint i=0;i<384;i++) s=fma(hidden[i],d[i*96+j],s);
            y[96*t+j]=s;
        }
        """)


def fused(p,h,s):
    return _fused()(inputs=[norm(h),p["glu"+s],p["down"+s]],grid=(h.size*4,1,1),
        threadgroup=(384,1,1),output_shapes=[h.shape],output_dtypes=[mx.float32])[0]


def pack_gemv(w):
    """24 literal bits, four exponent bits, per-32 row bitmap and exceptions."""
    v=np.asarray(w).view("<u4").reshape(-1,32)
    e=((v>>23)&255).astype("i")
    lo=(v&0x7fffff)|((v>>8)&0x800000)
    ids=(e-111).astype("u1")
    rare=(e<111)|(e>126)
    mask=np.packbits(rare,axis=1,bitorder="little").view("<u4").ravel()
    base=np.cumsum(rare.sum(1))-rare.sum(1)
    packed=np.stack([lo,lo>>8,lo>>16],-1).astype("u1")
    codes=(ids[:,::2]&15)|(ids[:,1::2]<<4)
    return tuple(mx.array(a) for a in (packed,codes,mask,base.astype("<u2"),e[rare].astype("u1")))


@cache
def _gemv():
    return mx.fast.metal_kernel(name="exact_inline_gemv",
        input_names=["x","raw","codes","mask","base","extra"],output_names=["y"],source="""
        uint j=thread_position_in_grid.x;
        float s=0.f;
        for(uint i=0;i<96;i++){
            uint t=i*768+j,g=t>>5,b=1u<<(t&31u);
            uint e=111u+((codes[t>>1]>>((t&1u)*4u))&15u);
            if(mask[g]&b) e=extra[base[g]+popcount(mask[g]&(b-1u))];
            uint h=raw[3*t+2];
            uint v=raw[3*t]|(uint(raw[3*t+1])<<8)|((h&127u)<<16)|((h&128u)<<24)|(e<<23);
            s=fma(x[i],as_type<float>(v),s);
        }
        y[j]=s;
        """)


def gemv(x,parts):
    return _gemv()(inputs=[x,*parts],grid=(768,1,1),threadgroup=(256,1,1),
                   output_shapes=[(768,)],output_dtypes=[mx.float32])[0]
