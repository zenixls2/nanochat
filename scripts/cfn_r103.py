"""R103: no repeated network block. Controls use the same trained weights."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts.srn_r96 import model as init,shifted,compare,train
from nanochat.cfn import predict,loss,switch,reference


def model():
    net=init("lt")
    rng=np.random.default_rng(103)
    for w in (net.params,net.m,net.v):
        del w["bias"]
        for name,shape,gain in (("memory",(32,32),.17),("memory2",(32,48),.17),
                                ("lag",(32,32),.06),("near",(5,32),.04),("leave",(32,1),.05)):
            w[name]=mx.array(rng.normal(0,gain,shape).astype("f")) if w is net.params else mx.zeros(shape)
    net.grad=mx.value_and_grad(lambda p,x,ds,y,d:loss(p,x,y))
    return net


def check():
    mx.random.seed(103)
    x,ds,y=shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(103)))
    net=model()
    p=dict(net.params,out=.06*mx.random.normal((32,32)),other=.06*mx.random.normal((32,32)))
    pr,r=predict(p,x)
    compare(pr.sum(-1),mx.ones_like(r),4e-6,0)
    compare(pr,predict(p,x,"dense")[0],5e-6,1e-4)
    compare(pr,mx.compile(lambda i:predict(p,i)[0])(x),5e-6,1e-4)
    for cut in (1,8,31,59):
        alt=mx.concatenate([x[:cut],(x[cut:]+17)%1015])
        compare(pr[:,:cut],predict(p,alt)[0][:,:cut],4e-6,0)
    alt=mx.concatenate([(x[:32]+13)%1015,x[32:]])
    local=predict(p,x,"ngram")[0]
    compare(local[:,38:],predict(p,alt,"ngram")[0][:,38:],1e-7,0)
    assert mx.abs(pr[:,38:]-predict(p,alt)[0][:,38:]).max().item()>1e-8
    for mode in ("ngram","field","static"):
        assert mx.abs(pr-predict(p,x,mode)[0]).max().item()>1e-7
    a,g=net.grad(p,x,ds,y,4)
    def ref(w):
        return -mx.log(mx.take_along_axis(predict(w,x,"dense")[0],y.T[...,None],-1)).mean()
    b,h=mx.value_and_grad(ref)(p)
    compare(a,b,3e-5,0)
    for k in g:
        compare(g[k],h[k],8e-6,4e-3)
        assert mx.abs(g[k]).max().item()>0,k
    z=mx.array([[[.0001,.9999,-90.,0.],[.9999,.0001,0.,-90.]]*32])
    compare(switch(z)[0],reference(z),1e-6,0)
    print("PASS CFN causal switch, finite suffix, dense phase, gradients, interventions, saturation",flush=True)


def score(p,val,d,n):
    @mx.compile
    def metrics(x,y):
        pr,r=predict(p,x)
        return mx.stack([-mx.log2(mx.take_along_axis(pr,y.T[...,None],-1)).sum(),r.sum()])
    bits,mass=sum(np.asarray(metrics(x,y),dtype=float) for x,_,y in map(shifted,val.split(32)))
    print("mean field prior",mass/val.numel(),flush=True)
    return bits/262007,None


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    train(data,out,model,check,48000 if out.name=="r103full" else 1024,score)
