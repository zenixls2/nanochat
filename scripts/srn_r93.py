"""R93: participation regularization and split innovation on the no-turn control."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import torch
from scripts.srn_r93_control import train,check
from scripts.srn_r92 import Selective,make,shifted,compare,forward,loss,predict


def concentration(bank):
    d = bank.shape[-1]
    a = bank.reshape(4,-1,d)
    a = a-a.mean(1,keepdims=True)
    c = (a.transpose(0,2,1)@a)/a.shape[1]
    t = (c*mx.eye(d)).sum((1,2))
    p = (d*(c*c).sum((1,2))/mx.maximum(t,1e-8)**2-1)/(d-1)
    return mx.where(t>1e-8,p,1.)


def objective(p,x,ds,y,depth,beta):
    saved = []
    nll = loss(dict(p,turn=p["turn"]*0.),x,ds,y,depth,memories=saved)
    return nll+beta*concentration(mx.concatenate(saved,2)).mean()


def build(width=4,beta=.01,split=True):
    net = Selective(make(False))
    for tree in (net.params,net.m,net.v):
        tree.update(write=mx.zeros((64+width,2*width)),centers=mx.zeros((5,width)),
                    radius_qk=mx.zeros((width,16)),radius_out=mx.zeros((width,32)))
        if split:
            tree["novelty"] = mx.zeros((64+width,2))
    net.params["write"] = mx.array(np.random.default_rng(92).normal(0,.05,(64+width,2*width)).astype(np.float32))
    net.grad = mx.value_and_grad(lambda p,x,d,y,k:objective(p,x,d,y,k,beta))
    return net


def verify():
    check()
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(93)))
    ds = mx.full((4,3),4)
    for d in (4,8,16):
        net = build(d)
        p = dict(net.params)
        p["radius_out"] = .1*mx.sin(mx.arange(d*32).reshape(d,32))
        p["out"] = .08*mx.sin(mx.arange(1024).reshape(32,32))
        p["other"] = -.9*p["out"]
        base = {k:v for k,v in p.items() if k!="novelty"}
        compare(predict(p,x),predict(base,x),3e-6,0)
        p["novelty"] = mx.sin(mx.arange((64+d)*2).reshape(-1,2))
        bank = []
        rows = list(forward(p,x,ds,memories=bank))
        prob = mx.concatenate([(m[...,None]*mx.softmax(z,-1)).sum(-2) for _,m,z,_ in rows],1)
        compare(prob.sum(-1),mx.ones((3,64)),3e-6,0)
        compare(prob[:,:35],predict(p,mx.concatenate([x[:35],(x[35:]+23)%1015]))[:,:35],3e-6,0)
        compare(prob[:1],predict(p,x[:,:1]),3e-6,0)
        a = mx.concatenate(bank,2)
        arr = np.array(a).astype(np.float64).reshape(4,-1,d)
        s = np.linalg.svd(arr-arr.mean(1,keepdims=True),compute_uv=False)
        expected = (d*(s**4).sum(1)/(s**2).sum(1)**2-1)/(d-1)
        np.testing.assert_allclose(np.array(concentration(a)),expected,atol=3e-5)
        compare(concentration(mx.zeros_like(a)),mx.ones((4,)),0,0)
        l,g = net.grad(p,x,ds,y,4)
        ref = -mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).mean()
        compare(l,ref+.01*float(expected.mean()),2e-5,0)
        assert mx.abs(g["novelty"]).max().item()>1e-10
        assert mx.abs(g["turn"]).max().item()==0.
    print("PASS R93 4/8/16 SVD, zero variance, gate identity, causal and batch independence, gradients",flush=True)


if __name__=="__main__":
    data,out = map(Path,sys.argv[1:])
    if out.name=="r93full":
        train(data,out,build,verify)
    else:
        for j,(d,b,split) in enumerate(((4,0.,True),(4,.01,False),(4,.01,True),(8,.01,True),(16,.01,True))):
            train(data,out.with_name(f"{out.name}-{j}"),lambda:build(d,b,split),
                  verify if not j else lambda:None,1024)
