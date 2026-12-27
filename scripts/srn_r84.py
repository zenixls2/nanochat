"""Matched R83 training, marginalized paths and independent replay."""
import sys,math
from pathlib import Path
import torch
import mlx.core as mx
from nanochat.srn_paths import PathAdam,exits
from nanochat.srn_exits import WEIGHTS,commit,project,norm,layers,logprob
from scripts.srn_r83 import check,main,make,shifted,compare
from nanochat.srn_lastkv import head


def verify_paths():
    check()
    opt = PathAdam(make(False))
    p = dict(opt.params)
    assert sum(a.size for a in p.values())==121870
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    x,_,y = shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(84)))
    for d in range(1,6):
        r,z = head(p,x,d)
        for t,a,b in exits(p,x,mx.full((4,2),d),d):
            compare(a[-1],r[t:t+16].transpose(1,0,2),4e-6,0)
            compare(b[-1],z[t:t+16].transpose(1,0,2,3),2e-5,1e-5)
    p["path"] = .18*mx.cos(mx.arange(64).reshape(32,2))
    ds = mx.array([[1,4],[3,2],[4,1],[2,3]])
    def oracle(w):
        state,total = None,0.
        for c,t in enumerate(range(0,64,16)):
            ids = x[t:t+16]
            for j,(h,diff,slots,tail) in enumerate(layers(w,ids,state,4)):
                r,z = project(w,ids,h,diff)
                if j==0:
                    paths = [r[...,0],r[...,1]]
                else:
                    paths2 = []
                    for i,m in enumerate(paths):
                        a = mx.sigmoid(norm(h)@(w["route"][:,0]+w["path"][:,i%2]))
                        paths2.extend([m*a,m*(1-a)])
                    paths = paths2
                mass = mx.stack([sum(paths[i::2]) for i in (0,1)],-1)
                total -= WEIGHTS[j]*logprob(mass,z,y[t:t+16]).sum()
            state = commit(state,slots,tail,ds[c])
        return total/y.size
    v,g = opt.grad(p,x,ds,y,4)
    ref,a = mx.value_and_grad(oracle)(p)
    compare(v,ref,2e-5,0)
    for k in g:
        compare(g[k],a[k],4e-6,2e-3)
    assert mx.abs(g["path"]).max().item()>0
    alt = mx.concatenate([x[:35],(x[35:]+13)%1015])
    for (t,r,z),(_,s,b),(_,u,_) in zip(exits(p,x,ds,4),exits(p,alt,ds,4),exits(p,x,ds,4,True)):
        compare(r.sum(-1),mx.ones(r.shape[:-1]),2e-6,0)
        compare(u[0],r[0],0,0)
        if t<35:
            compare(r[:,:,:35-t],s[:,:,:35-t],1e-6,0)
            compare(z[:,:,:35-t],b[:,:,:35-t],1e-6,0)
    print("PASS R84 121870, zero-path parity D1-5, enumerated paths, fused gradients and suffix",flush=True)


def score(p,val,d,size,reset=False):
    assert size==16
    @mx.compile
    def bits(x,y):
        rows = []
        for t,r,z in exits(p,x,mx.full((4,x.shape[1]),d),d,reset):
            rows.append(-logprob(r[-1],z[-1],y[t:t+16]).sum(-1)/math.log(2))
        return mx.stack(rows,-1)
    per = mx.concatenate([bits(x,y) for x,_,y in map(shifted,val.split(32))])
    assert mx.isfinite(per).all().item()
    return per.sum().item()/262007,per


def evaluate(p,val,d,size):
    b,rows = score(p,val,d,size)
    if d==3:
        reset,_ = score(p,val,d,size,True)
        print("D3 reset",reset,"by chunk bits/token",(rows.mean(0)/16).tolist(),flush=True)
    return b,rows


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),optimizer=PathAdam,
         verify_model=verify_paths,evaluate=evaluate)
