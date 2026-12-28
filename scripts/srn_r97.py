"""R97 guard, screens and from-scratch training. Same R96 output and schedule."""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
import mlx.core as mx
from nanochat.srn_jointkv import probabilities,loss,decode,joint,moments,block
from scripts.srn_r96 import model as transformer,train,shifted,compare,blocks,schedule,digest
from scripts.srn_r96_paired import validation

ARMS = ("plain","entry","exit","recover","product")


def model(arm):
    assert arm in ARMS or arm=="product_exit"
    net = transformer("lt")
    if arm!="plain":
        rng = np.random.default_rng(97)
        for tree in (net.params,net.m,net.v):
            a,b = mx.split(tree["glu2"],2,-1)
            tree["glu2"] = mx.concatenate([a[:,:322],b[:,:322]],-1)
            tree["down2"] = tree["down2"][:322]
            for k,shape in dict(init_b=(32,4),lift=(3,32),feedback=(3,32),
                                latent=(64,3),edges=(3,16),bias_b=(4,4)).items():
                tree[k] = mx.zeros(shape)
                if tree is net.params:
                    tree[k] = 2*mx.eye(4) if k=="bias_b" else mx.array(
                        rng.normal(0,.1,shape).astype(np.float32))
    assert sum(t.size for t in net.params.values())==122775
    net.grad = mx.value_and_grad(lambda p,x,ds,y,d:loss(p,x,y,arm))
    return net


def check(arm):
    net = model(arm)
    p = dict(net.params)
    mx.random.seed(97)
    for k in ("out","other"):
        p[k] = .04*mx.random.normal(p[k].shape)
    x,ds,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(97)))
    trace = []
    prob = probabilities(p,x,arm,trace)
    compare(prob.sum(-1),mx.ones((3,64)),5e-6,0)
    assert mx.max(mx.abs(prob-probabilities(net.params,x,arm))).item()>1e-5
    for cut in (1,16,35,53):
        alt = mx.concatenate([x[:cut],(x[cut:]+17)%1015])
        compare(prob[:,:cut],probabilities(p,alt,arm)[:,:cut],4e-6,0)
    error = 0.
    t = 0
    for i,*row in trace:
        if i=="cache":
            h,b,k,v = row
            assert k.shape==v.shape==(3,4,16,8)
            hh,bb = decode(p,k,v,t)
            compare(hh,h,0,0)
            error = max(error,mx.max(mx.abs(b-bb)).item())
            t += 16
        else:
            T,b = row
            compare(T.sum(-1),mx.ones_like(b),2e-6,0)
            compare(b.sum(-1),mx.ones_like(b[...,0]),3e-6,0)
            compare(joint(moments(b)),b,2e-6,0)
            if arm.startswith("product"):
                m = moments(b)
                compare(m[...,2],m[...,0]*m[...,1],2e-6,0)
            assert b.min().item()>=-1e-6
    assert error<1e-5 and (arm!="recover" or t==64)
    if arm in ("entry","exit","recover"):
        # Compare explicit path sums on the first position to the recurrence.
        b = np.asarray(mx.softmax(mx.fast.rms_norm(p["E"][x[0,0]],None,1e-5)@p["init_b"],-1))
        for _,T,_ in trace[:5]:
            b = (b.reshape(-1,4,1)*np.asarray(T[0,0])).reshape(-1)
        np.testing.assert_allclose(b.reshape(-1,4).sum(0),np.asarray(trace[4][2][0,0]),atol=2e-6)
        assert mx.max(mx.abs(prob-probabilities(dict(p,edges=p["edges"]*0),x,arm))).item()>1e-8
    def ref(w):
        return -mx.log(mx.take_along_axis(probabilities(w,x,arm),y.T[...,None],-1)).mean()
    l,g = net.grad(p,x,ds,y,4)
    v,h = mx.value_and_grad(ref)(p)
    compare(l,v,2e-5,0)
    for k in g:
        compare(g[k],h[k],6e-6,3e-3)
    # Only a later chunk contributes; gradients must cross the history edge.
    def later(emb):
        w = dict(p,E=emb)
        _,cache = block(w,x[:16].T,None,0,arm)
        hidden,_ = block(p,x[16:32].T,cache,16,arm)
        return hidden.sum()
    assert mx.max(mx.abs(mx.grad(later)(p["E"]))).item()>1e-8
    print("PASS R97",arm,"causal, gradient, state and cache; max roundtrip",error,flush=True)


def evaluate(p,val,arm):
    def score(x,y):
        pred = probabilities(p,x,arm)
        return -mx.log2(mx.take_along_axis(pred,y.T[...,None],-1)).sum()
    f = mx.compile(score)
    return sum(f(x,y).item() for x,_,y in map(shifted,val.split(32)))/262007


def screen(data,arms):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(4)
    cache = data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    val,_ = validation(data)
    for arm in arms:
        check(arm)
        net = model(arm)
        assert abs(evaluate(net.params,val,arm)-3.9571462)<3e-6
        step = net.build(4)
        rng = torch.Generator().manual_seed(83)
        for i,(x,ds,y) in enumerate(blocks(cache,0,512,rng),1):
            l,net.params,net.m,net.v = step(net.params,net.m,net.v,x,ds,y,
                mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            mx.async_eval(l,net.params,net.m,net.v)
            if i==64:
                mx.eval(l,net.params,net.m,net.v)
                start = time.monotonic()
        mx.eval(l,net.params,net.m,net.v)
        rate = round(448*2048/(time.monotonic()-start))
        assert math.isfinite(l.item())
        print("screen",arm,rate,"BPB",evaluate(net.params,val,arm),flush=True)
        mx.clear_cache()


if __name__=="__main__":
    data,out = map(Path,sys.argv[1:])
    arm = out.name[3:]
    if arm=="screen":
        screen(data,ARMS)
    else:
        train(data,out,lambda:model(arm),lambda:check(arm),48000,
              lambda p,val,d,n:(evaluate(p,val,arm),None))
