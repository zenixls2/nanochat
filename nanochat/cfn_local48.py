"""Selective read VJP in the moving frame, reset inverse every eight tokens."""
from functools import cache
import mlx.core as mx
from .cfn_phase48 import fused


@cache
def reverse():
    return mx.fast.metal_kernel(name="local48_reverse",
        input_names=["z","clock","q","dy"],output_names=["parts","values"],source="""
        uint i=threadgroup_position_in_grid.x, lane=thread_position_in_threadgroup.x;
        uint j=i%48, row=i/48, col=24*(j/12)+lane;
        float2 state=float2(0), saved[8], adj=float2(0);
        float energy=0, es[8], de=0;
        for(uint t=0;t<64;t++){
            uint a=(row*64+t)*288;
            float k=1.f/(1.f+exp(-z[a+j+48]));
            float r=exp(-.5f*k*k*k*k);
            float angle=3.12f/(1.f+exp(-(z[a+j+96]+clock[j])));
            float c=cos(angle), s=sin(angle);
            state=r*float2(c*state.x+s*state.y,c*state.y-s*state.x)
                    +float2(k*z[a+192+col],0.f);
            energy=r*r*energy+k*k;
            if(t%8==7){ saved[t/8]=state; es[t/8]=energy; }
        }
        for(int t=63;t>=0;t--){
            if(t%8==7){ state=saved[t/8]; energy=es[t/8]; }
            uint p=row*64+t, a=p*288, b=p*48+j;
            float k=1.f/(1.f+exp(-z[a+j+48]));
            float r=exp(-.5f*k*k*k*k), v=z[a+192+col];
            float u=1.f/(1.f+exp(-(z[a+j+96]+clock[j])));
            float c=cos(3.12f*u), s=sin(3.12f*u);
            float o=tanh(z[a+j+144]), phi=3.14159265f*o;
            float2 h=float2(cos(phi),sin(phi));
            float inv=rsqrt(1.f+energy), g=dy[p*96+col]*inv;
            float dq=g*dot(state,h);
            float offset=g*q[b]*dot(state,float2(-h.y,h.x))*3.14159265f*(1.f-o*o);
            adj+=g*q[b]*h;
            de-=.5f*dq*q[b]*inv*inv;
            float2 carried=state-float2(k*v,0.f);
            float old=energy-k*k;
            float dk=adj.x*v+2.f*k*de-2.f*k*k*k*(dot(adj,carried)+2.f*old*de);
            float dt=dot(adj,float2(carried.y,-carried.x))*3.12f*u*(1.f-u);
            values[(p*12+j%12)*96+col]=k*adj.x;
            float sq=simd_sum(dq), sk=simd_sum(dk*k*(1.f-k));
            float st=simd_sum(dt), so=simd_sum(offset);
            if(lane==0){
                parts[b*4]=sq; parts[b*4+1]=sk;
                parts[b*4+2]=st; parts[b*4+3]=so;
            }
            adj=r*float2(c*adj.x-s*adj.y,c*adj.y+s*adj.x);
            de*=r*r;
            state=float2(c*carried.x-s*carried.y,c*carried.y+s*carried.x)/r;
            energy=old/(r*r);
        }
        """)


@mx.custom_function
def local(z,clock):
    return fused(z,clock)


@local.vjp
def vjp(inputs,dy,out):
    z,clock=inputs
    n=len(z)
    q=mx.softmax(z[...,:48].reshape(n,64,4,12),-1)
    d,dv=reverse()(inputs=[z,clock,q,dy],grid=(n*48*24,1,1),threadgroup=(24,1,1),
                   output_shapes=[(n,64,48,4),(n,64,12,96)],output_dtypes=[mx.float32]*2)
    dq=d[...,0].reshape(q.shape)
    dq=q*(dq-(q*dq).sum(-1,keepdims=True))
    return (mx.concatenate([dq.reshape(n,64,48),d[...,1],d[...,2],d[...,3],dv.sum(2)],-1),
            d[...,2].sum((0,1)).reshape(clock.shape))
