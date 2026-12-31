"""Independent-coordinate control with the exact R122 forward tensor shapes."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from scripts import cfn107 as compact
from scripts.cfn105_train import train,shared,score,shifted,compare,predict
from nanochat.cfn_wide import loss,adam_update
from nanochat.cfn_grouped import rate


def initial():
    expanded=compact.expand(compact.initial("xor8"),"xor8")
    # Break every link to factors before creating Adam state.
    return {k:mx.array(np.array(v,copy=True)) for k,v in expanded.items()}


class Dense:
    def __init__(self):
        self.params=initial()
        self.m={k:mx.zeros_like(v) for k,v in self.params.items()}
        self.v=self.m.copy()

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            l,g=mx.value_and_grad(loss)(p,x,y)
            return l,*adam_update(p,m,v,g,rate(lr,True),c1,c2)
        return step


def check():
    compact.check("xor8",True)
    p=initial()
    assert sum(v.size for v in p.values())==717008
    assert all(v.dtype==mx.float32 for v in p.values())
    x,_,y=compact.fixture()
    raw=compact.initial("xor8")
    baseline=compact.expand(raw,"xor8")
    for k in p:
        assert mx.array_equal(p[k],baseline[k]).item()
    # Nonuniform test heads only; training starts from fresh zero heads.
    mx.random.seed(131)
    for k in ("out","other"):
        raw[k]=.12*mx.random.normal(raw[k].shape)
    z=compact.expand(raw,"xor8")
    for k in ("out","other"):
        p[k]=z[k]
    pr=predict(p,x)
    compare(pr,predict(compact.expand(raw,"xor8",dense=True),x),5e-6,1e-4)
    for cut in (1,17,51):
        changed=mx.concatenate([x[:cut],(x[cut:]+43)%1015])
        compare(pr[:,:cut],predict(p,changed)[:,:cut],6e-6,0)
    def ref(w):
        return -mx.log(mx.take_along_axis(predict(w,x,"scan"),y.T[...,None],-1)).mean()
    l,g=mx.value_and_grad(loss)(p,x,y)
    a,h=mx.value_and_grad(ref)(p)
    compare(l,a,2e-5,0)
    for k in p:
        compare(g[k],h[k],8e-6,3e-3)
        assert mx.abs(g[k]).max().item()>0,k
    assert mx.abs(g["lag1"][:12,:12]+g["lag1"][12:24,12:24]).max().item()>1e-8
    print("PASS R131 717008 independent FP32 coordinates, R122 initialization, scan gradients and causal cuts",flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    train(data,out,Dense,check,48000,score,prepare_data=shared)
