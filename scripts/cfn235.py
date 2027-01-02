"""Screen a fused Metal phase/energy prefix on learned R228 activation streams."""
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,batches,digest,check
from nanochat.cfn_wide import read,heads,predict


def candidate():
    prefix=mx.fast.metal_kernel(name="cfn_phase_energy",input_names=["z","clock"],
        output_names=["scale","key","theta"],source="""
        uint i=thread_position_in_grid.x;
        uint j=i%32, row=i/32;
        float angle=0.f,cost=0.f,energy=0.f;
        for(uint t=0;t<64;t++){
            uint a=(row*64+t)*224+j, b=(row*64+t)*32+j;
            float k=1.f/(1.f+exp(-z[a+32]));
            float dt=1.f/(1.f+exp(-(z[a+64]+clock[j])));
            angle+=3.12f*dt;
            cost+=.5f*(k*k)*(k*k);
            float c=cost-16.f, w=k*exp(c);
            energy+=w*w;
            theta[b]=angle;
            key[b]=w;
            scale[b]=rsqrt(exp(2.f*c)+energy);
        }
        """)
    def run(z,clock):
        n=len(z)
        assert z.shape==(n,64,224) and clock.shape==(4,8)
        assert z.dtype==clock.dtype==mx.float32
        scale,k,t=prefix(inputs=[z,clock],grid=(32*n,1,1),threadgroup=(32,1,1),
                         output_shapes=[(n,64,32)]*3,output_dtypes=[mx.float32]*3)
        def split(x):
            return x.reshape(n,64,4,-1).swapaxes(1,2)
        q,_,_,o,v=mx.split(z,[32,64,96,128],-1)
        q=mx.softmax(split(q),-1)*split(scale)
        phi=split(t+np.pi*mx.tanh(o))
        a=mx.concatenate([q*mx.cos(phi),q*mx.sin(phi)],-1)
        b=mx.concatenate([split(k*mx.cos(t)),split(k*mx.sin(t))],-1)
        return (mx.tril(a@b.swapaxes(-1,-2))@split(v)).swapaxes(1,2).reshape(n,64,96)
    return mx.compile(run)


def main(data):
    mx.set_cache_limit(48<<20)
    path=data/"r228/exits.npz"
    cache=data/"r93control/train.u16"
    assert digest(path)=="0b1ae1b73660401a0ade90d3cb18cd1647d1733c376638e42b80e7b6ac6171de"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    p,decode=build(228)
    check(p,decode)
    raw=mx.load(str(path))
    assert {k:v.shape for k,v in raw.items()}=={k:v.shape for k,v in p.items()}
    w=decode(raw)
    ref=mx.compile(lambda z,c:read(z,c,"phase","selective"))
    fast=candidate()
    for x,y in [next(batches(cache))]:
        assert mx.array_equal(x[1:],y[:-1]).item()
        hidden=[]
        heads(dict(w,_src_trace=hidden),x)
        assert len(hidden)==3
        for i,s in enumerate("123"):
            z=hidden[i]
            clock=w["clock"+s]
            a,b=ref(z,clock),fast(z,clock)
            mx.eval(a,b)
            changed=fast(mx.concatenate([z[:,:31],z[:,31:]+1],1),clock)
            assert mx.array_equal(changed[:,:31],b[:,:31]).item()
            assert mx.max(mx.abs(changed[:,31:]-b[:,31:])).item()>1e-5
            assert mx.isfinite(b).all().item()
            mismatch=(a.view(mx.uint32)!=b.view(mx.uint32)).sum().item()
            print(s,"different FP32",mismatch,"max abs",mx.max(mx.abs(a-b)).item())
            times=[[],[]]
            for j in range(34):
                for k in (j%2,1-j%2):
                    f=(ref,fast)[k]
                    start=perf_counter()
                    for _ in range(32):
                        mx.async_eval(f(z,clock))
                    mx.synchronize()
                    if j>=2:
                        times[k].append((perf_counter()-start)*1e6/32)
            print("read us baseline/fused",np.median(times,axis=1),"eligible",not mismatch,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
