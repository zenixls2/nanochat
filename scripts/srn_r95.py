"""Check every gradient against R93 before timing scheduled versus R94 training."""
from pathlib import Path
import sys
import mlx.core as mx
import torch
from nanochat.srn_wave import wave,loss,fused,fuse,pack,norm,adam
from nanochat.srn_backprop import adam_update
from scripts.srn_r94 import verify as previous,build as baseline,bench,forward,control,compare,shifted


def build(fast=False):
    net = control()
    net.grad = mx.value_and_grad(lambda p,x,ds,y,d:loss(p,x,ds,y,d,fast))
    if fast=="adam":
        def compile_step(d):
            def step(p,m,v,x,ds,y,lr,c1,c2):
                l,g = net.grad(p,x,ds,y,d)
                return l,*adam(p,m,v,g,lr,c1,c2)
            return mx.compile(step)
        net.build = compile_step
    return net


def verify(fast=False):
    previous("glu")
    if fast:
        if fast=="pack":
            vals = [mx.random.normal((3,16,n)) for n in (32,32,4)]
            grad = mx.random.normal((3,16,68))
            def target(fn):
                return mx.grad(lambda args:(fn(*args)*grad).sum())(vals)
            for v1,v2 in zip(target(pack),target(lambda z,a,s:mx.concatenate([z,norm(a),s],-1))):
                compare(v1,v2,3e-6,2e-5)
        a = mx.random.uniform(shape=(4,3,64,2))
        v = mx.random.normal((*a.shape,32))
        g,s = mx.random.normal(v.shape[1:]),mx.random.normal(a.shape[1:])
        def test(fn):
            def obj(pair):
                f,m = fn(*pair)
                return (g*f).mean()+(m*s).mean()
            return mx.value_and_grad(obj)([v,a])
        val,u = test(fused)
        ref,w = test(lambda v,a:fuse(v,a,.125,True))
        compare(val,ref,2e-6,0)
        for one,two in zip(u,w):
            compare(one,two,1e-7,1e-4)
    opt = build(fast)
    p = dict(opt.params)
    if fast=="adam":
        rand = lambda: {k:mx.random.normal(v.shape) for k,v in p.items()}
        args = p,rand(),{k:mx.square(v) for k,v in rand().items()},rand(),mx.array(.01),mx.array(.1),mx.array(.001)
        for a,b in zip(adam(*args),adam_update(*args)):
            for k in p:
                compare(a[k],b[k],2e-6,2e-5)
    mixed = fast=="mixed"
    for name in ("out","other","radius_qk","radius_out","centers","position","position2","short","blend"):
        p[name] = .08*mx.random.normal(p[name].shape)
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(95)))
    for ds in (mx.array([[1,2,4],[4,3,1],[2,4,3],[1,1,1]]),mx.full((4,3),4)):
        mass,z = wave(p,x,ds,fast)
        ref = list(forward(p,x,ds))
        compare(mass,mx.concatenate([r for _,r,_,_ in ref],1),.01 if mixed else 4e-6,1e-5)
        compare(z,mx.concatenate([a for _,_,a,_ in ref],1),.08 if mixed else 1e-5,2e-5)
        prob = (mass[...,None]*mx.softmax(z,-1)).sum(-2)
        compare(prob.sum(-1),mx.ones((3,64)),3e-6,0)
        for cut in (11,33,49):
            b,c = wave(p,mx.concatenate([x[:cut],(x[cut:]+29)%1015]),ds,fast)
            compare(prob[:,:cut],(b[...,None]*mx.softmax(c,-1)).sum(-2)[:,:cut],3e-6,0)
        l,g = opt.grad(p,x,ds,y,4)
        v,h = control().grad(p,x,ds,y,4)
        compare(l,-mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).mean(),2e-5,0)
        compare(l,v,.005 if mixed else 2e-5,0)
        for k in g:
            if mixed:
                assert mx.all(mx.isfinite(g[k])).item()
            else:
                compare(g[k],h[k],6e-6,3e-3)
        if mixed:
            err = sum(mx.square(g[k]-h[k]).sum() for k in g)/sum(mx.square(h[k]).sum() for k in g)
            print("BF16 relative gradient error",mx.sqrt(err).item())
            assert err.item()<.03**2
    print("PASS R95 mixed + full commits, last read masks, all logits and gradients",flush=True)


if __name__=="__main__":
    data,out = map(Path,sys.argv[1:])
    fast = {"r95pad":"pad","r95pack":"pack","r95bench":False,"r95adam":"adam","r95mixed":"mixed"}.get(out.name,True)
    if out.name=="r95full":
        from scripts.srn_r93_control import train
        train(data,out,lambda:build(True),lambda:verify(True),48000)
    else:
        bench(data,"glu",custom=(lambda:verify(fast),lambda:[baseline("glu"),build(fast)]))
