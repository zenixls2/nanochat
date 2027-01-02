"""Reallocate 18432 FFN coefficients to phase projections; fixed ClimbMix budget."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from nanochat.cfn_exact import objective
from nanochat.cfn_wide import predict, read


def setup(name,base=None):
    if base is None:
        from scripts.cfn212_full import setup as base
    heads={"r226":1,"r227":4,"r228":4}[name]
    p,decode=base()
    rng=np.random.default_rng(226)
    for s in "0123":
        a,b=mx.split(p["glu"+s],2,-1)
        p["glu"+s]=mx.concatenate([a[:,:368],b[:,:368]],1)
        p["down"+s]=p["down"+s][:368]
        if s!="0":
            src=p["src"+s]
            assert src.shape==(96,160)
            parts=[]
            for w in mx.split(src[:,:64],4,1):
                parts.extend([w,mx.array(rng.normal(0,float(np.asarray(w).std()),(96,16)).astype("f"))])
            p["src"+s]=mx.concatenate(parts+[src[:,64:]],1)
    def unpack(w):
        z=decode(w)
        if name=="r228":
            z["selective"]=mx.array(1.)
        for s in "123":
            clock=mx.tile(w["clock"+s].reshape(-1),2)
            z["clock"+s]=clock if heads==1 else clock.reshape(heads,-1)
        return z
    return p,unpack


def check(p,unpack):
    assert sum(a.size for a in p.values())==785104 and all(a.dtype==mx.float32 for a in p.values())
    assert sum(a.size for k,a in p.items() if k.startswith(("glu","down")))==423936
    rng=np.random.default_rng(2261)
    w=dict(p)
    for k in ("out","other","extra_out","extra_other"):
        w[k]=mx.array(rng.normal(0,.03,w[k].shape).astype("f"))
    y=mx.array(np.random.default_rng(107).integers(1015,size=(64,2),dtype=np.int32))
    x=mx.concatenate([mx.full((1,2),1015,mx.int32),y[:-1]])
    assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
    z=unpack(w)
    clock=z["clock1"].reshape(-1,32) if z["clock1"].ndim==1 else z["clock1"]
    # Explicit per-head signed kernel independent of the packed phase implementation.
    t=mx.array(rng.normal(size=(2,64,224)).astype("f"))
    parts=[mx.split(a,len(clock),-1) for a in mx.split(t,[32,64,96,128],-1)]
    truth=[]
    selective="selective" in z
    for c,(q,k,d,o,v) in zip(clock,zip(*parts)):
        k=mx.sigmoid(k)
        angle=mx.cumsum(3.12*mx.sigmoid(d+c),1)
        if selective:
            state=mx.zeros((2,8,2,24))
            # Only past writes decay. The stabilizing 1 is added at read time.
            energy=mx.zeros((2,8))
            rows=[]
            for i in range(64):
                r=mx.exp(-.5*k[:,i]**4)
                energy=energy*r*r+k[:,i]**2
                a=angle[:,i]
                basis=mx.stack([mx.cos(a),mx.sin(a)],-1)
                state=r[...,None,None]*state+(k[:,i,:,None]*basis)[...,None]*v[:,i,None,None,:]
                b=a+np.pi*mx.tanh(o[:,i])
                query=mx.softmax(q[:,i],-1)/mx.sqrt(1+energy)
                vec=query[...,None]*mx.stack([mx.cos(b),mx.sin(b)],-1)
                rows.append((vec[...,None]*state).sum((1,2)))
            truth.append(mx.stack(rows,1))
            continue
        delta=(angle+np.pi*mx.tanh(o))[:,:,None,:]-angle[:,None,:,:]
        q=mx.softmax(q,-1)/mx.sqrt(1+mx.cumsum(k*k,1))
        truth.append(mx.tril((q[:,:,None,:]*k[:,None,:,:]*mx.cos(delta)).sum(-1))@v)
    def close(a,b,atol=1e-5,rtol=1e-4):
        np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=atol,rtol=rtol)
    actual=read(t,z["clock1"],"phase","selective" if selective else None)
    close(actual,mx.concatenate(truth,-1),3e-5)
    if selective:
        assert mx.abs(actual-read(t,z["clock1"],"phase")).max().item()>.01
        print("PASS selective recurrence, squared retention energy, intervention",flush=True)
    run=mx.compile(predict)
    pr=run(z,x)
    close(pr.sum(-1),mx.ones_like(pr[...,0]))
    close(pr,predict(z,x,"scan"))
    for cut in (1,7,16,33,63):
        alt=mx.concatenate([x[:cut],(x[cut:]+47)%1015])
        close(pr[:,:cut],run(z,alt)[:,:cut],1e-6,0)
    def slow(a):
        return -mx.log(mx.take_along_axis(predict(unpack(a),x,"scan"),y.T[...,None],-1)).mean()
    l,g=mx.value_and_grad(lambda a:objective(unpack(a),x,y))(w)
    r,h=mx.value_and_grad(slow)(w)
    close(l,r)
    for k in w:
        close(g[k],h[k],3e-5,3e-3)
        assert 0<mx.abs(g[k]).max().item()<float("inf"),k
    assert mx.max(mx.abs(pr-run(dict(z,read1=mx.zeros_like(z["read1"])),x))).item()>1e-7
    print("PASS 785104 FP32 FFN 423936 M32 V96 heads",len(clock),"direct phase, scan, causal, shifted CE gradients and read intervention",flush=True)


if __name__=="__main__":
    import torch
    from scripts.cfn225 import train
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    data,out=map(Path,sys.argv[1:])
    p,unpack=setup(out.name)
    train(data,out,lambda:p,lambda w:check(w,unpack),lambda w,x,y:objective(unpack(w),x,y))
