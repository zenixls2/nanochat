"""R95: commit the last KV before the last attention; batch the independent suffix."""
from functools import cache
import mlx.core as mx
from .srn_lastkv_fast import norm, reads as stem_read
from .srn_metal import weights, glu
from .srn_depth_mix import prior,transport,_observed
from .srn_fusion import fuse


def keys(kv):
    k = kv[...,:8].transpose(0,2,1)
    return k,mx.sigmoid(k),kv[...,8:]


@cache
def write_kernel(backward):
    setup = """
      uint r=threadgroup_position_in_grid.x, k=thread_position_in_threadgroup.x;
      uint i=32*r+k;
      float x=a[i];
      float u=rsqrt(simd_sum(x*x)/32.f+1e-5f);
    """
    if not backward:
        return mx.fast.metal_kernel(name="r95_features",input_names=["z","a","scale"],
            output_names=["f"],source=setup+"""
              f[68*r+k]=z[i]; f[68*r+32+k]=x*u;
              if (k<4) f[68*r+64+k]=scale[4*r+k];
            """)
    return mx.fast.metal_kernel(name="r95_features_vjp",input_names=["a","g"],
        output_names=["dz","da","ds"],source=setup+"""
          float b=g[68*r+32+k];
          dz[i]=g[68*r+k];
          da[i]=u*(b-(x*u)*simd_sum(b*x*u)/32.f);
          if (k<4) ds[4*r+k]=g[68*r+64+k];
        """)


@mx.custom_function
def pack(z,a,scale):
    assert z.shape==a.shape and z.shape[-1]==32 and scale.shape==(*z.shape[:-1],4)
    return write_kernel(False)(inputs=[z,a,scale],grid=(z.size,1,1),threadgroup=(32,1,1),
        output_shapes=[(*z.shape[:-1],68)],output_dtypes=[mx.float32])[0]


@pack.vjp
def pack_vjp(inputs,g,out):
    z,a,scale = inputs
    return tuple(write_kernel(True)(inputs=[a,g],grid=(z.size,1,1),threadgroup=(32,1,1),
        output_shapes=[z.shape,a.shape,scale.shape],output_dtypes=[mx.float32]*3))


def ffn(p,a,suffix):
    x = norm(a)
    w,b = p["glu"+suffix],p["down"+suffix]
    if "mixed" in p:
        x = x.astype(mx.bfloat16)@w.astype(mx.bfloat16)
        return (glu(x.astype(mx.float32)).astype(mx.bfloat16)@b.astype(mx.bfloat16)).astype(mx.float32)
    return glu(x@w)@b


def refine(p,i,h,z,q,anchor,bias,ell,scale):
    k,sk,v = anchor
    w = weights((q@k)*(8**-.5),mx.sigmoid(q)@sk,bias)[0]
    att,short = mx.split((w@v)@p["read2"],2,1)
    a = h+z+att
    after = a+ffn(p,a,"2")
    if "step" in p and i>=3:
        after = h+mx.sigmoid(p["step"])*(after-h)
    if i>1:
        after = h+mx.sigmoid(p["damping"])*(after-h)
    features = pack(z,att,scale) if "packed" in p else mx.concatenate([z,norm(att),scale],-1)
    value,gate = mx.split((features@p["write"])*(68**-.5),2,-1)
    ell = ell+mx.sigmoid(gate)*value
    return after,after+(short-att),ell,.25*(ell-p["centers"][i])


@cache
def fusion_kernel(reverse):
    start = """
        uint i=thread_position_in_grid.x, r=i/32;
        uint n=threads_per_grid.x, rows=n/32;
        float mass=0.f, h=0.f, ss=0.f, u[4], t[4];
        for (uint j=0;j<4;j++) mass+=a[j*rows+r];
        float d=max(mass,1e-30f);
        for (uint j=0;j<4;j++) {
            u[j]=a[j*rows+r]/d;
            t[j]=v[j*n+i]*u[j];
            h+=t[j]; ss+=t[j]*t[j];
        }
    """
    if not reverse:
        return mx.fast.metal_kernel(name="r95_fuse",input_names=["v","a"],output_names=["f","m"],
            source=start+"f[i]=h+.125f*(h*h-ss); if (!(i%32)) m[r]=mass;")
    return mx.fast.metal_kernel(name="r95_fuse_vjp",input_names=["v","a","g","s"],
        output_names=["dv","da"],source=start+"""
        float avg=0.f, c[4];
        for (uint j=0;j<4;j++) {
            float q=g[i]*(1.f+.25f*(h-t[j]));
            dv[j*n+i]=u[j]*q;
            c[j]=simd_sum(q*v[j*n+i]);
            avg+=u[j]*c[j];
        }
        if (!(i%32)) for (uint j=0;j<4;j++)
            da[j*rows+r]=s[r]+(c[j]-(mass>=1e-30f?avg:0.f))/d;
        """)


@mx.custom_function
def fused(v,a):
    assert v.shape==(*a.shape,32) and a.shape[0]==4 and v.dtype==a.dtype==mx.float32
    return tuple(fusion_kernel(False)(inputs=[v,a],grid=(v.size//4,1,1),threadgroup=(256,1,1),
        output_shapes=[v.shape[1:],a.shape[1:]],output_dtypes=[mx.float32]*2))


@fused.vjp
def fused_backward(inputs,grads,outputs):
    v,a = inputs
    return tuple(fusion_kernel(True)(inputs=[v,a,*grads],grid=(v.size//4,1,1),threadgroup=(256,1,1),
        output_shapes=[v.shape,a.shape],output_dtypes=[mx.float32]*2))


def aligned(p):
    """Pad tied matrices once, outside the recurrent critical path."""
    p = dict(p)
    for suffix in ("","2"):
        up = p["glu"+suffix]
        down = p["down"+suffix]
        assert up.shape==(32,670) and down.shape==(335,32)
        p["glu"+suffix] = mx.pad(up.reshape(32,2,335),[(0,0),(0,0),(0,17)]).reshape(32,704)
        p["down"+suffix] = mx.pad(down,[(0,17),(0,0)])
    return p


def wave(p,x,ds,fast=False):
    assert len(x)==64 and p["write"].shape==(68,8) and "novelty" not in p
    if fast=="pad":
        p = aligned(p)
    if fast=="pack":
        p = dict(p,packed=True)
    if fast=="mixed":
        p = dict(p,mixed=True)
    e = p["E"][x.T]
    stem = e+mx.concatenate([e[:,:1],e[:,:-1]],1)@p["lag"]
    normalized = norm(stem)
    full = normalized@p["memory"]
    bias = mx.concatenate([p["position2"],p["short"]])
    blend = mx.sigmoid(p["blend"])
    t = mx.arange(64)
    lag = t[:,None]-t
    history,anchor = [],[]
    chunks,final = [],[]
    for c in range(4):
        sl = slice(c*16,c*16+16)
        stem_kv = full[:,sl,8:]
        def read_history(j,here):
            if not c:
                return here
            near = prev[j]+blend[j]*(history[-1]-prev[j])
            return mx.concatenate([*history[:-1],near,here],1)
        att = stem_read(full[:,sl,:8],read_history(0,stem_kv),lag[sl,:sl.stop],p["position"])@p["read"]
        a = stem[:,sl]+normalized[:,sl]+att
        h = a+ffn(p,a,"")
        ell = .5*mx.log(mx.mean(h*h,-1,keepdims=True)+1e-5)
        ell = mx.concatenate([ell,mx.zeros((*ell.shape[:-1],3))],-1)
        scale = .25*(ell-p["centers"][0])
        rows = []
        for i in range(1,5):
            z = norm(h)
            proj = z@p["memory2"]
            qk = proj[...,:16]+scale@p["radius_qk"]
            q = qk[...,:8]
            kv = mx.concatenate([qk[...,8:],proj[...,16:]],-1)
            if i==1:
                deep = kv
                anchor.append(kv)
                fixed = keys(mx.concatenate(anchor,1) if c else kv)
                source = keys(read_history(1,kv)) if c else fixed
            elif c<3:
                deep = mx.where(ds[c,:,None,None]>=i,kv,deep)
            if i==4:
                final.append((h,z,q,ell,scale))
                break
            h,s,ell,scale = refine(p,i,h,z,q,source if i==1 else fixed,bias,ell,scale)
            rows.append((h,s,scale))
        prev = stem_kv,anchor[-1]
        history.append(deep)
        chunks.append(rows)
    # Earlier queries see the future keys only behind the causal mask.
    h,z,q,ell,scale = [mx.concatenate(group,1) for group in zip(*final)]
    h,s,_,scale = refine(p,4,h,z,q,fixed,bias,ell,scale)
    def collect(j,last):
        head = mx.concatenate([mx.stack([row[j] for row in ch]) for ch in chunks],2)
        return mx.concatenate([head,last[None]],0)
    u = norm(collect(0,h))
    a = prior(p,u[0])[...,None]*transport(p,u)
    v = mx.stack([norm(collect(1,s)),u],-2)+(collect(2,scale)@p["radius_out"])[...,None,:]
    f,mass = fused(v,a) if fast else fuse(v,a,.125)
    reps = mx.stack([f[...,0,:]@p["out"],f[...,1,:]@p["other"]],-2)
    return mass,reps@p["E"].T+p["gate"][x.T%16][...,None,:]


def loss(p,x,ds,y,d,fast=False):
    assert d==4
    mass,z = wave(p,x,ds,fast)
    ll = _observed(z,y.T)[0]
    b = ll.max(-1,keepdims=True)
    return -(mx.log((mass*mx.exp(ll-b)).sum(-1))+b[...,0]).mean()


@cache
def optimizer():
    return mx.fast.metal_kernel(name="r95_update",input_names=["p","m","v","g","lr","c1","c2"],
        output_names=["weight","first","second"],source="""
          uint i=thread_position_in_grid.x;
          float f=.9f*m[i]+.1f*g[i], s=.999f*v[i]+.001f*(g[i]*g[i]);
          first[i]=f; second[i]=s;
          weight[i]=p[i]-lr*(f/c1/(sqrt(s/c2)+1e-8f));
        """)


def adam(p,m,v,g,lr,c1,c2):
    result = {},{},{}
    for k,w in p.items():
        outputs = optimizer()(inputs=[w,m[k],v[k],g[k],lr,c1,c2],
            grid=(w.size,1,1),threadgroup=(min(256,w.size),1,1),
            output_shapes=[w.shape]*3,output_dtypes=[mx.float32]*3)
        for out,value in zip(result,outputs):
            out[k] = value
    return result
