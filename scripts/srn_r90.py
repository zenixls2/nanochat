"""R90 matched training and frozen radial interventions."""
import sys
from pathlib import Path
import math
import torch
import mlx.core as mx
from scripts.srn_r89 import verify as previous,make,shifted,compare,FusionAdam,forward,loss,logprob,predict,main
from nanochat.srn_exits import radius


class Radial(FusionAdam):
    def __init__(self,net):
        super().__init__(net)
        for tree in (self.params,self.m,self.v):
            tree.update(damping=mx.zeros((1,)),radius_qk=mx.zeros((16,)),radius_out=mx.zeros((32,)))


def verify():
    previous()
    opt = Radial(make(False))
    p = dict(opt.params)
    assert sum(v.size for v in p.values())==122051
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(90)))
    ds = mx.array([[1,2,3],[4,1,3],[2,3,4],[4,4,4]])
    old = {k:v for k,v in p.items() if not k.startswith("radius")}
    old["persistent"] = mx.zeros((1,))
    compare(loss(p,x,ds,y,4),loss(old,x,ds,y,4,mode="fixed"),2e-6,0)
    for k in ("radius_qk","radius_out"):
        p[k] = .2*mx.cos(mx.arange(p[k].size))
    def oracle(w):
        return -sum(logprob(r,z,y[t:t+16]).sum() for t,r,z,_ in
                    forward(w,x,ds,explicit=True))/y.size
    l,g = opt.grad(p,x,ds,y,4)
    ref,b = mx.value_and_grad(oracle)(p)
    compare(l,ref,2e-5,0)
    for k in g:
        compare(g[k],b[k],5e-6,3e-3)
    for k in ("radius_qk","radius_out","damping"):
        assert mx.abs(g[k]).max().item()>1e-10
    trace = []
    list(forward(p,x,ds,trace=trace))
    for j,(h,_,q,_,anchor,_) in enumerate(trace):
        z = mx.fast.rms_norm(h,None,1e-5)
        raw = z@p["memory2"]
        compare(q,raw[...,:8]+radius(h)*p["radius_qk"][:8],2e-6,0)
        if j%4==0:
            compare(anchor[:,-16:,:8],raw[...,8:16]+radius(h)*p["radius_qk"][8:],2e-6,0)
            compare(anchor[:,-16:,8:],raw[...,16:],2e-6,0)
        assert anchor is trace[j//4*4][4]
    prob = predict(p,x)
    compare(prob.sum(-1),mx.ones((3,64)),3e-6,0)
    for cut in (15,16,35,49):
        changed = mx.concatenate([x[:cut],(x[cut:]+55)%1015])
        compare(prob[:,:cut],predict(p,changed)[:,:cut],3e-6,0)
    print("PASS R90 zero lift, Q/K map, values, anchor, gradients, mass and suffix",flush=True)


def evaluate(p,val,d,size):
    w = dict(p)
    for key,bit in (("radius_qk",1),("radius_out",2)):
        if not d&bit:
            w[key] = mx.zeros_like(w[key])
    f = mx.compile(lambda x,y:loss(w,x,mx.full((4,x.shape[1]),4),y,4)*y.size)
    return sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/(math.log(2)*262007),None


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),optimizer=Radial,
         verify_model=verify,evaluate=evaluate,conditions=(3,2,1,0))
