"""FP32 R78 Mix training only. Checkpoint and prediction stay unchanged."""
from functools import cache
import mlx.core as mx
from .srn_repr import compact, rms, VECTOR
from .srn_hybrid import HybridAdam


@cache
def kernel():
    return mx.fast.metal_kernel(
        name="r79_observed", input_names=["z","ids"], output_names=["ll","delta"],
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;
        uint start = 1024 * row;
        uint y = ids[row >> 1];
        float hi = -INFINITY;
        for (uint v=lane; v<1024; v+=32) hi=max(hi,z[start+v]);
        hi = simd_max(hi);
        float total = 0;
        float weights[32];
        for (uint j=0; j<32; ++j) {
            weights[j] = exp(z[start+32*j+lane]-hi);
            total += weights[j];
        }
        total = simd_sum(total);
        if (!lane) ll[row] = (z[start+y]-hi)-log(total);
        for (uint j=0; j<32; ++j) {
            uint v = 32*j+lane;
            delta[start+v] = float(v==y)-weights[j]/total;
        }
        """)


@mx.custom_function
def _observed(z,y):
    assert z.shape==(*y.shape,2,1024) and z.dtype==mx.float32 and y.dtype==mx.int32
    return tuple(kernel()(inputs=[z,y],grid=(64*y.size,1,1),threadgroup=(32,1,1),
                          output_shapes=[z.shape[:-1],z.shape],output_dtypes=[z.dtype,z.dtype]))


@_observed.vjp
def _vjp(inputs,grads,outputs):
    # Private delta is saved only for the first-order derivative of ll.
    return grads[0][...,None]*outputs[1],mx.zeros_like(inputs[1])


def loss(p,x,f,y,d):
    h = rms(compact(p,p["E"][x],[None]*min(2,d),VECTOR+"W"))
    u = h@mx.concatenate([p["out"],p["other"]],-1)
    z = u.reshape(*x.shape,2,32)@p["E"].T+p["gate"][x%16][...,None,:]
    logs = _observed(z,y)[0]
    r = mx.sigmoid(h@p["route"])
    offset = logs.max(-1,keepdims=True)
    prob = (mx.exp(logs-offset)*mx.concatenate([r,1-r],-1)).sum(-1)
    return -(mx.log(prob)+offset[...,0]).mean()


class FastAdam(HybridAdam):
    def __init__(self,net):
        super().__init__(net,"mix")
        self.grad = mx.value_and_grad(loss)

    def step(self,batch,depth,i):
        return super().step(batch,min(2,depth),i)
