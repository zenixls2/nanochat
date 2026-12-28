"""R94: first-order FP32 R93 training primitives for Apple GPUs."""
from functools import cache
import mlx.core as mx


# One SIMD group per query; each lane owns at most two keys. The two
# distributions have disjoint local/remote supports within each window.
_ROW = """
    uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;
    int end = N - T + int(row % T);
    uint base = row*N;
"""


@cache
def kernels():
    forward = mx.fast.metal_kernel(name="r94_weights",input_names=["dot","remote","bias"],
        output_names=["w","inv"],source=_ROW+"""
        for (uint a=0; a<2; ++a) {
            int length = a ? 12 : 48;
            float x[2], total = 0.f, hi = -INFINITY;
            for (int j=0;j<2;j++) {
                uint col = lane+32*j;
                int lag = end-int(col);
                bool local_ok = lag>=0 && lag<length;
                x[j] = local_ok ? dot[base+col]+bias[48*a+lag] : -INFINITY;
                hi = max(hi,x[j]);
                if (lag>=length) total += remote[base+col];
            }
            hi = simd_max(hi);
            float r = 1.f/(simd_sum(total)+1e-6f);
            if (!lane) inv[2*row+a] = r;
            float e0 = exp(x[0]-hi), e1 = exp(x[1]-hi);
            float z = 1.f/simd_sum(e0+e1);
            for (int j=0;j<2;j++) {
                uint col = lane+32*j;
                if (col<N) {
                    int lag = end-int(col);
                    w[base+(row/T+a)*T*N+col] = lag>=length ?
                        remote[base+col]*r : (j ? e1 : e0)*z;
                }
            }
        }
        """)
    backward = mx.fast.metal_kernel(name="r94_weight_vjp",input_names=["w","inv","g"],
        output_names=["dd","dr","db"],source=_ROW+"""
        float dx[2]={0,0}, dy[2]={0,0};
        for (uint a=0;a<2;a++) {
            int length = a ? 12 : 48;
            uint start = base+(row/T+a)*T*N;
            float local_sum=0, remote_sum=0;
            for (int j=0;j<2;j++) {
                uint col=lane+32*j;
                if (col<N) {
                    float v=w[start+col]*g[start+col];
                    if (end-int(col)>=length) remote_sum+=v;
                    else local_sum+=v;
                }
            }
            local_sum=simd_sum(local_sum);
            remote_sum=simd_sum(remote_sum);
            for (int j=0;j<2;j++) {
                uint col=lane+32*j;
                int lag=end-int(col);
                if (lag<0) continue;
                if (lag>=length) dy[j]+=(g[start+col]-remote_sum)*inv[2*row+a];
                else dx[j]+=w[start+col]*(g[start+col]-local_sum);
            }
            for (int lag=lane;lag<length;lag+=32) {
                int col = end-lag;
                db[row*60+48*a+lag] = col<0 ? 0.f :
                    w[start+col]*(g[start+col]-local_sum);
            }
        }
        for (int j=0;j<2;j++) {
            uint col=lane+32*j;
            if (col<N) {dd[base+col]=dx[j];dr[base+col]=dy[j];}
        }
        """)
    return forward,backward


@mx.custom_function
def weights(dot,remote,bias):
    b,t,n = dot.shape
    assert (t==16 or t==n==64) and n in (16,32,48,64) and bias.shape==(60,)
    assert dot.dtype==remote.dtype==bias.dtype==mx.float32
    return tuple(kernels()[0](inputs=[dot,remote,bias],template=[("N",n),("T",t)],
        grid=(32*b*t,1,1),threadgroup=(32,1,1),output_shapes=[(b,2*t,n),(b,t,2)],
        output_dtypes=[mx.float32]*2))


@weights.vjp
def weights_backward(inputs,grads,outputs):
    b,t,n = inputs[0].shape
    dd,dr,db = kernels()[1](inputs=[*outputs,grads[0]],template=[("N",n),("T",t)],
        grid=(32*b*t,1,1),threadgroup=(32,1,1),
        output_shapes=[(b,t,n),(b,t,n),(b*t,60)],output_dtypes=[mx.float32]*3)
    return dd,dr,db.sum(0)


def reads(q,kv,lag,pos,short):
    k,v = kv[...,:8],kv[...,8:]
    assert lag.shape==(q.shape[1],k.shape[1]) and pos.shape==(48,) and short.shape==(12,)
    dot = (q@k.transpose(0,2,1))*(8**-.5)
    remote = mx.sigmoid(q)@mx.sigmoid(k).transpose(0,2,1)
    return weights(dot,remote,mx.concatenate([pos,short]))[0]@v


@cache
def glu_kernels():
    setup = """
        uint i = thread_position_in_grid.x;
        uint j = i + (i/D)*D;
        float x = a[j];
        float s = 1.f/(1.f+exp(-x));
    """
    return (mx.fast.metal_kernel(name="r94_glu",input_names=["a"],output_names=["y"],
                source=setup+"y[i]=(x*s)*a[j+D];"),
            mx.fast.metal_kernel(name="r94_glu_vjp",input_names=["a","g"],output_names=["da"],
                source=setup+"""
                    da[j] = (g[i]*a[j+D])*s*(1.f+x*(1.f-s));
                    da[j+D] = g[i]*(x*s);
                """))


def glu_call(a,g=None):
    d = a.shape[-1]//2
    assert a.dtype==mx.float32 and d*2==a.shape[-1]
    return glu_kernels()[int(g is not None)](inputs=[a] if g is None else [a,g],
        template=[("D",d)],grid=(a.size//2,1,1),threadgroup=(256,1,1),
        output_shapes=[(*a.shape[:-1],d) if g is None else a.shape],output_dtypes=[a.dtype])[0]


@mx.custom_function
def glu(a):
    return glu_call(a)


@glu.vjp
def glu_backward(a,g,y):
    return glu_call(a,g)
