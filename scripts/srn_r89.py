"""Matched R89 persistent evidence training and ablation."""
from pathlib import Path
import sys
import math
import mlx.core as mx
import torch
from scripts.srn_r88 import checks,main,make,shifted,compare,FusionAdam,forward,loss,logprob,predict


class Persistent(FusionAdam):
    def __init__(self,net):
        super().__init__(net)
        for tree in (self.params,self.m,self.v):
            tree["persistent"] = mx.array([-1. if tree is self.params else 0.])
            tree["damping"] = mx.zeros((1,))


def verify():
    checks()
    opt = Persistent(make(False))
    p = dict(opt.params)
    assert sum(a.size for a in p.values())==122004
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(89)))
    ds = mx.array([[1,2,3],[4,1,3],[2,3,4],[4,4,4]])
    def oracle(w):
        return -sum(logprob(r,z,y[t:t+16]).sum() for t,r,z,_ in
                    forward(w,x,ds,explicit=True,mode="reference"))/y.size
    l,g = opt.grad(p,x,ds,y,4)
    ref,b = mx.value_and_grad(oracle)(p)
    compare(l,ref,2e-5,0)
    for k in g:
        compare(g[k],b[k],5e-6,3e-3)
    for k in ("persistent","damping"):
        assert mx.abs(g[k]).max().item()>1e-10
    trace = []
    list(forward(p,x,ds,trace=trace))
    for i,(_,_,_,_,anchor,_) in enumerate(trace):
        assert anchor.shape[1]==16*(i//4+1)
        assert anchor is trace[i//4*4][4]
        if i>=4:
            compare(anchor[:,:-16],trace[i-4][4],0,0)
    prob = predict(p,x)
    for cut in (15,16,35,49):
        changed = mx.concatenate([x[:cut],(x[cut:]+55)%1015])
        compare(prob[:,:cut],predict(p,changed)[:,:cut],3e-6,0)
    base = {k:v for k,v in p.items() if k not in ("persistent","damping")}
    near = dict(p,persistent=mx.array([-80.]),damping=mx.array([80.]))
    compare(predict(near,x),predict(base,x),3e-6,0)
    print("PASS R89 independent reads, all gradients, immutable prefix, future edits, R88 limit",flush=True)


def evaluate(p,val,d,size):
    mode = {3:"both",1:"off",2:"undamped"}[d]
    f = mx.compile(lambda x,y:loss(p,x,mx.full((4,x.shape[1]),4),y,4,mode=mode)*y.size)
    if d==3:
        print("evidence / step",*[mx.sigmoid(p[k]).item() for k in ("persistent","damping")],flush=True)
    return sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/(math.log(2)*262007),None


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),optimizer=Persistent,
         verify_model=verify,evaluate=evaluate,conditions=(3,1,2))
