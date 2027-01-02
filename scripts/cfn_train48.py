"""Compare R233 Metal adjoint and MLX under paired full optimizer steps."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,check,digest,batches,objective,optimizer,schedule,predict
from nanochat.cfn_phase48 import fused
from nanochat.cfn_wide import read


def close(a,b):
    aa,bb=np.asarray(a),np.asarray(b)
    assert np.isfinite(aa).all() and np.isfinite(bb).all()
    np.testing.assert_allclose(aa,bb,atol=3e-5,rtol=3e-3)


def verify(p,decode,x,y,mode="train48"):
    from nanochat.cfn_local48 import local
    check(p,decode)
    rng=np.random.default_rng(246)
    clock=decode(p)["clock1"]
    for shift in (0.,-6.,6.):
        a=rng.normal(size=(3,64,288)).astype("f")
        a[:,:,48:96]+=shift
        z=mx.array(a)
        probe=mx.array(rng.normal(size=(3,64,96)).astype("f")/64)
        def loss(w,fast):
            h,c=w
            out=(local(h,c) if mode=="local48" else fused(h,c,training=True)) if fast else read(h,c,"scan","selective")
            return (out*probe).sum()
        results=[mx.value_and_grad(lambda w:loss(w,fast))((z,clock)) for fast in (False,True)]
        (l,(g,b)),(r,(h,d))=results
        for u,v in ((l,r),(g,h),(b,d)):
            close(u,v)
        print("shift",shift,"max src/clock gradient error",mx.abs(g-h).max().item(),
              mx.abs(b-d).max().item(),flush=True)
    assert mx.array_equal(x[1:],y[:-1]).item() and mx.all(x[0]==1015).item()
    w=p.copy()
    for k in ("out","other","extra_out","extra_other"):
        w[k]=mx.array(rng.normal(0,.03,w[k].shape).astype("f"))
    z=decode(w)
    pr=predict(z,x,mode)
    for t in (1,17,32,63):
        alt=mx.concatenate([x[:t],(x[t:]+37)%1015])
        close(pr[:,:t],predict(z,alt,mode)[:,:t])
    assert mx.abs(pr-predict(dict(z,read1=mx.zeros_like(z["read1"])),x,mode)).max().item()>1e-6
    def slow(weights):
        q=predict(decode(weights),x,"scan")
        return -mx.log(mx.take_along_axis(q,y.T[...,None],-1)).mean()
    a,g=mx.value_and_grad(slow)(w)
    b,h=mx.compile(mx.value_and_grad(lambda v:objective(decode(v),x,y,mode)))(w)
    close(a,b)
    for k in w:
        close(g[k],h[k])
        assert mx.abs(h[k]).max().item()>0,k
    print("PASS full shifted CE, future cuts, intervention, scan gradients",len(w),flush=True)


def main(data,mode="train48"):
    assert mode in ("train48","local48")
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p,decode=build(233)
    x,y=next(batches(cache))
    if mode=="local48":
        base=decode
        decode=lambda w:dict(base(w),ordered_lookup=mx.array(1.))
    verify(p,decode,x[:,:2],y[:,:2],mode)
    mx.clear_cache()
    update,_,_=optimizer(p)
    def make(mode):
        @mx.compile
        def step(w,m,v,x,y,lr,a,b):
            l,g=mx.value_and_grad(lambda t:objective(decode(t),x,y,mode))(w)
            return l,*update(w,m,v,g,lr,a,b)
        return step
    steps=[make("phase"),make(mode)]
    states=[(p,mx.zeros(785104),mx.zeros(785104)) for _ in steps]
    stream=batches(cache)
    times=[]
    losses=[[],[]]
    for block in range(36):
        args=[]
        for j in range(16):
            i=block*16+j+1
            args.append((*next(stream),mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i)))
        mx.eval(args,states)
        pair=[0.,0.]
        for k in (block%2,1-block%2):
            mx.synchronize()
            start=perf_counter()
            for batch in args:
                l,*states[k]=steps[k](*states[k],*batch)
                mx.async_eval(l,states[k])
            mx.synchronize()
            pair[k]=(perf_counter()-start)/16
            assert np.isfinite(l.item())
            losses[k].append(l.item())
        if block>=4:
            times.append(pair)
    ratio=np.divide(*np.array(times).T)
    ci=np.median(np.random.default_rng(246).choice(ratio,(10000,32)),1)
    print("full step ms",np.median(times,0)*1000,"paired speed",np.median(ratio),
          "95%",np.quantile(ci,[.025,.975]),"wins",sum(ratio>1),"/32",
          "last losses",np.array(losses)[:,-1],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
