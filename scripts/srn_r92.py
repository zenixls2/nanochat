"""Selective writes: shared training and frozen interventions."""
import sys
import math
from pathlib import Path
import numpy as np
import torch
import mlx.core as mx
from scripts.srn_r91 import Memory,verify as previous,main,make,shifted,compare,forward,logprob,predict,loss
from scripts.srn_r83 import data_for,batches,schedule


class Selective(Memory):
    def __init__(self,net):
        super().__init__(net)
        for tree in (self.params,self.m,self.v):
            del tree["innovation"]
            tree.update(write=mx.zeros((68,8)),centers=mx.zeros((5,4)),
                        radius_qk=mx.zeros((4,16)),radius_out=mx.zeros((4,32)))
        self.params["write"] = mx.array(np.random.default_rng(92).normal(0,.05,(68,8)).astype(np.float32))


def mask(p,d):
    if d==3:
        return p
    w = p["write"]
    if d==1:
        return dict(p,write=w*(mx.arange(8)<4))
    if d==2:
        return dict(p,write=w*((mx.arange(68)[:,None]//32)!=1))
    if d==4:
        return dict(p,write=w*0.)
    assert d==5
    return dict(p,turn=p["turn"]*0.)


def verify():
    previous()
    opt = Selective(make(False))
    p = dict(opt.params)
    assert sum(v.size for v in p.values())==122775
    for k in ("out","other","turn","radius_qk","radius_out","centers"):
        a = p[k]
        p[k] = .08*mx.cos(mx.arange(a.size).reshape(a.shape)+a.size)
    p["other"] = -.8*p["out"]
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(92)))
    ds = mx.array([[1,2,3],[4,1,3],[2,3,4],[4,4,4]])
    def oracle(w):
        return -sum(logprob(r,z,y[t:t+16]).sum() for t,r,z,_ in
                    forward(w,x,ds,explicit=True))/y.size
    l,g = opt.grad(p,x,ds,y,4)
    ref,b = mx.value_and_grad(oracle)(p)
    compare(l,ref,2e-5,0)
    for k in g:
        compare(g[k],b[k],5e-6,3e-3)
    for part in mx.split(g["write"],2,1):
        assert mx.abs(part[32:64]).max().item()>1e-10
    for d in (3,1,2,4,5):
        w = mask(p,d)
        pr = predict(w,x)
        compare(pr.sum(-1),mx.ones((3,64)),3e-6,0)
        alt = mx.concatenate([x[:31],(x[31:]+91)%1015])
        compare(pr[:,:31],predict(w,alt)[:,:31],3e-6,0)
        compare(-mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean(),
                loss(w,x,mx.full((4,3),4),y,4),2e-5,0)
    trace = []
    list(forward(mask(p,4),x,ds,trace=trace))
    for row in trace:
        compare(row[-1],row[-2],0,0)
    print("PASS R92 packed write and gate gradients, no-write identity, five causal replays",flush=True)


def evaluate(p,val,d,size):
    w = mask(p,d)
    f = mx.compile(lambda x,y:loss(w,x,mx.full((4,x.shape[1]),4),y,4)*y.size)
    return sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/(math.log(2)*262007),None


def screen(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    verify()
    mx.clear_cache()
    cache,val = data_for(data,out)
    opt = Selective(make(False))
    step = opt.build(4)
    for d in (1,4,5):
        net = Selective(make(False))
        net.params = mask(net.params,d)
        assert abs(evaluate(net.params,val,3,16)[0]-3.9571462)<3e-6
        gen = torch.Generator().manual_seed(83)
        for i,batch in enumerate(batches(cache,1024),1):
            x,_,y = shifted(batch)
            a = torch.rand((4,32),generator=gen)
            ds = mx.array((1+(a>.05).int()+(a>.2).int()+(a>.65).int()).numpy())
            l,p,net.m,net.v = step(net.params,net.m,net.v,x,ds,y,
                mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            net.params = mask(p,d)
            mx.eval(l,net.params,net.m,net.v)
            assert math.isfinite(l.item())
        assert i==1024
        print("fresh arm",d,"1024 BPB",evaluate(net.params,val,3,16)[0],flush=True)
    cache.unlink()


if __name__=="__main__":
    data,out = map(Path,sys.argv[1:])
    if out.name=="r92screen":
        screen(data,out)
    else:
        main(data,out,optimizer=Selective,verify_model=verify,evaluate=evaluate,conditions=(3,1,2,4,5))
