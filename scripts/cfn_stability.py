"""Bound updates without an archive of past weights. Training split only."""
import sys
from time import monotonic
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.cfn_repeat import build,batches,check,digest,objective,optimizer,schedule,ordered_check
from nanochat.cfn_wide import heads,read,predict


def limit(w,d):
    d=mx.clip(d,-.01,.01)
    ratio=mx.sqrt(mx.sum(d*d)/mx.maximum(mx.sum(w*w),1e-20))
    return d*mx.minimum(1.,.01/mx.maximum(ratio,1e-20))


def fields(z,x,y,inspect=None):
    # Inject only zeros, differentiate w.r.t. the read outputs, never update.
    src=[]
    heads(dict(z,_src_trace=src),x)
    loss=lambda a:objective(dict(z,_history_delta=a),x,y)
    l,g=mx.value_and_grad(loss)(mx.zeros((3,32,64,96)))
    assert abs(l.item()-objective(z,x,y).item())<2e-5 and len(src)==3
    def split(a):
        return np.asarray(a,dtype=float).reshape(32,64,4,-1).transpose(1,0,2,3)
    def pr(a):
        gram=a@a.swapaxes(-1,-2)
        return np.mean(np.trace(gram,axis1=-2,axis2=-1)**2/
                       np.maximum((gram**2).sum((-2,-1)),1e-100))
    for j,t in enumerate(src):
        bias=z["clock"+str(j+1)]
        fn=lambda a:read(a,bias,"phase","selective")
        dv=mx.grad(lambda a:mx.sum(fn(a)*g[j]))(t)[...,192:]
        q,k,dt,off,v=map(split,mx.split(t,[48,96,144,192],-1))
        k=1/(1+np.exp(-k))
        r=np.exp(-.5*k**4)
        theta=np.cumsum(3.12/(1+np.exp(-dt-np.asarray(bias))),0)
        phi=theta+np.pi*np.tanh(off)
        q=np.exp(q-q.max(-1,keepdims=True))
        q/=q.sum(-1,keepdims=True)
        basis=lambda a:np.concatenate([np.cos(a),np.sin(a)],-1)
        dup=lambda a:np.concatenate([a,a],-1)
        b=dup(k)*basis(theta)
        state=np.zeros((32,4,24,24))
        e=np.zeros((32,4,12))
        a=np.empty_like(b)
        outputs=np.empty_like(v)
        for i in range(64):
            e=r[i]**2*e+k[i]**2
            state=dup(r[i])[...,None]*state+b[i,...,None]*v[i,...,None,:]
            a[i]=dup(q[i]/np.sqrt(1+e))*basis(phi[i])
            outputs[i]=np.einsum("bhi,bhij->bhj",a[i],state)
            if i==31:
                mid=state.copy()
        np.testing.assert_allclose(outputs,split(fn(t)),atol=3e-5,rtol=3e-3)
        adj=np.zeros_like(state)
        upstream=split(g[j])
        back=np.empty_like(v)
        for i in reversed(range(64)):
            adj+=a[i,...,None]*upstream[i,...,None,:]
            back[i]=np.einsum("bhi,bhij->bhj",b[i],adj)
            if i==31:
                stats=pr(mid),pr(adj)
            adj*=dup(r[i])[...,None]
        ref=split(dv)
        err=np.linalg.norm(back-ref)/np.linalg.norm(ref)
        assert err<.001,err
        print("layer",j+1,"position 32 real state/adjoint PR",stats,"dV relative error",err,flush=True)
        if inspect is not None:
            inspect(j+1,a,b,dup(r),v,upstream)


def run(cache,bounded,swap,seed=107,out=None):
    p,decode=build(233,seed)
    unpack=lambda w:dict(decode(w),ordered_lookup=mx.array(1.))
    check(p,unpack)
    update,flat,view=optimizer(p)
    loss=lambda w,x,y:objective(unpack(w),x,y)
    @mx.compile
    def step(w,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(loss)(w,x,y)
        new,m,v=update(w,m,v,g,lr,c1,c2)
        raw=flat(w)
        if bounded:
            new=view(raw+limit(raw,flat(new)-raw))
        d=flat(new)-raw
        stats=mx.stack([mx.max(mx.abs(d)),mx.sqrt(mx.sum(d*d)/mx.sum(raw*raw))])
        return new,m,v,mx.maximum(0.,stats),l
    m=v=mx.zeros(785104)
    peak=mx.zeros(2)
    stream=batches(cache)
    steps=48000 if out is not None else 4096
    if out is not None:
        assert not swap and seed==107 and "torch" not in sys.modules
        out.mkdir()
        mx.clear_cache()
    mx.eval(p,m,v)
    begin=monotonic()
    for start in range(1,steps+1,2):
        pair=[next(stream),next(stream)]
        for i,(x,y) in enumerate(pair[::-1] if swap else pair,start):
            p,m,v,s,l=step(p,m,v,x,y,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            peak=mx.maximum(peak,s)
            mx.async_eval(p,m,v,peak,l)
        if out is not None and (i%4096==0 or i==steps):
            mx.eval(p,m,v,peak,l)
            assert np.isfinite(l.item()) and np.isfinite(np.asarray(peak)).all()
            if bounded:
                assert max(np.asarray(peak))<=.010001
            print(i,"bounded",bounded,"NLL",l.item(),"peak abs/relative",np.asarray(peak),
                  "seconds",monotonic()-begin,"MLX peak MiB",mx.get_peak_memory()/2**20,flush=True)
            assert all(mx.array_equal(x[1:],y[:-1]).item() and mx.all(x[0]==1015).item()
                       for x,y in pair)
    assert i==steps and np.isfinite(l.item()) and np.isfinite(np.asarray(peak)).all()
    if bounded:
        assert max(np.asarray(peak))<=.010001
    if out is not None:
        assert next(stream,None) is None
        assert sum(a.size for a in p.values())==785104 and all(a.dtype==mx.float32 for a in p.values())
        assert mx.all(mx.isfinite(flat(p))).item()
        path=out/"exits.npz"
        mx.savez(str(path),**p)
        back=mx.load(str(path))
        assert back.keys()==p.keys() and all(mx.array_equal(back[k].view(mx.uint32),a.view(mx.uint32)).item()
                                            for k,a in p.items())
        print(i,"replay",digest(path),flush=True)
        return
    test=mx.compile(loss)
    values=[]
    for i in range(128):
        x,y=next(stream)
        values.append(test(p,x,y).item())
        if i==0:
            z=unpack(p)
            ref=-mx.log(mx.take_along_axis(predict(z,x),y.T[...,None],-1)).mean().item()
            assert abs(ref-values[0])<2e-5
            if not swap:
                fields(z,x,y)
    assert np.isfinite(values).all()
    print("bounded",bounded,"swapped",swap,"peak abs/relative",np.asarray(peak),
          "suffix NLL",np.mean(values),flush=True)
    return np.asarray(flat(p),dtype=float),np.array(values)


def main(data,seed=107,out=None):
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    mx.set_cache_limit(48<<20)
    ordered_check(*build(233,seed),cache)
    print("initialization",seed,flush=True)
    for size in (.0001,.1,1.):
        d=np.array([0.,.001,-.02,.5],dtype="f")
        w=np.full(4,size,dtype="f")
        c=d.clip(-.01,.01).astype(float)
        np.testing.assert_allclose(np.asarray(limit(mx.array(w),mx.array(d))),
            c*min(1,.01*np.linalg.norm(w)/np.linalg.norm(c)),rtol=1e-6)
    if out is not None:
        assert out.name in ("r254a","r254b") and out.parent==data
        return run(cache,out.name=="r254b",False,seed,out)
    for bounded in (False,True):
        p,a=run(cache,bounded,False,seed)
        q,b=run(cache,bounded,True,seed)
        print("order relative L2",np.linalg.norm(p-q)/np.linalg.norm(p),
              "max abs",np.max(np.abs(p-q)),"NLL shift",(b-a).mean(),flush=True)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[2]!="replicate":
        main(Path(sys.argv[1]),out=Path(sys.argv[2]))
        sys.exit(0)
    for seed in ((202,303) if sys.argv[2:]==["replicate"] else (107,)):
        main(Path(sys.argv[1]),seed)
