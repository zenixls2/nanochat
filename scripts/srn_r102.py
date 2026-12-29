"""R102: train and verify the finite field against explicit causal pairs."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts.srn_r96 import model as lt,shifted,train,compare
from nanochat.srn_field import probabilities,loss,chunk,rotate


def model():
    net = lt("lt")
    rng = np.random.default_rng(102)
    for tree in (net.params,net.m,net.v):
        del tree["bias"]
        def weight(shape,gain):
            if tree is not net.params or not gain:
                return mx.zeros(shape)
            return mx.array(rng.normal(0,gain,shape).astype("f"))
        for s in ("","2"):
            tree["memory"+s] = weight((32,56),32**-.5)
            tree["lag"+s] = weight((32,32),.06)
            tree["near"+s] = weight((5,32),.04)
        tree["init_b"] = weight((32,4),.12)
        tree["angle"] = weight((16,),0)
    assert sum(v.size for v in net.params.values())==122704
    net.grad = mx.value_and_grad(lambda p,x,ds,y,d:loss(p,x,y))
    return net


def check():
    net = model()
    mx.random.seed(102)
    x,ds,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(102)))
    p = dict(net.params,out=.04*mx.random.normal((32,32)),other=.04*mx.random.normal((32,32)),
             angle=.1*mx.random.normal((16,)))
    pr = probabilities(p,x)
    compare(pr.sum(-1),mx.ones_like(pr[...,0]),5e-6,0)
    compare(pr,probabilities(p,x,"dense"),4e-6,1e-4)
    compare(pr,mx.compile(lambda a:probabilities(p,a))(x),4e-6,1e-4)
    for cut in (1,15,16,34,57):
        alt = mx.concatenate([x[:cut],(x[cut:]+41)%1015])
        compare(pr[:,:cut],probabilities(p,alt)[:,:cut],5e-6,0)
    for arm in ("reset","flat","straight","nolocal"):
        change = mx.abs(pr-probabilities(p,x,arm))
        assert change.max().item()>1e-9
        if arm=="reset":
            assert change[:,:16].max().item()==0
    h,(f,v) = chunk(p,x[:16].T)
    assert f.shape==(3,1,4,33) and v.shape==(3,6,32)
    compare(rotate(rotate(h,p["angle"]),-p["angle"]),h,5e-6,2e-6)
    def ref(w):
        return -mx.log(mx.take_along_axis(probabilities(w,x,"dense"),y.T[...,None],-1)).mean()
    a,g = net.grad(p,x,ds,y,4)
    b,r = mx.value_and_grad(ref)(p)
    compare(a,b,2e-5,0)
    for key in g:
        compare(g[key],r[key],8e-6,4e-3)
        assert mx.abs(g[key]).max().item()>0,key
    print("PASS R102 field vs explicit causal pairs, gradients, rotation, interventions, suffix",flush=True)


def score(p,val,d,n):
    @mx.compile
    def bits(x,y):
        return -mx.log2(mx.take_along_axis(probabilities(p,x),y.T[...,None],-1)).sum()
    return sum(bits(x,y).item() for x,_,y in map(shifted,val.split(32)))/262007,None


if __name__=="__main__":
    data,out = map(Path,sys.argv[1:])
    train(data,out,model,check,48000,score)
