"""Step-independent moment damping; training-only behavior and order screen."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn_stability import (build,batches,check,digest,objective,optimizer,
                                   schedule,ordered_check,limit,predict)


def autonomous(w,m,v,g):
    m=.9*m+.1*g
    v=.999*v+.001*g*g
    d=-.0032*m/(mx.sqrt(v+m*m)+1e-8)
    return w+limit(w,d),m,v


def verify():
    rng=np.random.default_rng(255)
    w=rng.normal(size=1024).astype("f")
    m=v=np.zeros_like(w)
    for scale in (1.,0.,1e-4,100.):
        g=scale*rng.standard_normal(1024).astype("f")
        a,b,c=mx.compile(autonomous)(*map(mx.array,(w,m,v,g)))
        mm=.9*m.astype(float)+.1*g.astype(float)
        vv=.999*v.astype(float)+.001*g.astype(float)**2
        d=-.0032*mm/(np.hypot(np.sqrt(vv),mm)+1e-8)
        assert abs(d).max()<=.0032
        d*=min(1.,.01*np.linalg.norm(w)/np.linalg.norm(d))
        for got,ref in zip((a,b,c),(w+d,mm,vv)):
            np.testing.assert_allclose(np.asarray(got),ref,rtol=3e-6,atol=4e-7)
        w,m,v=map(np.asarray,(a,b,c))
    print("PASS autonomous FP64 moment, damping and update checks",flush=True)


def run(cache,auto,swap,observe=None,adjust=None):
    p,decode=build(233,107)
    unpack=lambda w:dict(decode(w),ordered_lookup=mx.array(1.))
    update,flat,view=optimizer(p)
    def loss(w,x,y):
        return objective(unpack(w),x,y)
    @mx.compile
    def step(w,m,v,x,y,*args):
        l,g=mx.value_and_grad(loss)(w,x,y)
        raw=flat(w)
        if auto:
            assert not args
            z,m,v=autonomous(raw,m,v,flat(g))
            new=view(z)
        else:
            a,m,v=update(w,m,v,g,*args)
            new=view(raw+limit(raw,flat(a)-raw))
        d=flat(new)-raw
        stats=mx.stack([mx.abs(d).max(),mx.sqrt((d*d).sum()/(raw*raw).sum())])
        return new,m,v,l,stats
    @mx.compile
    def distribution(w,x):
        return predict(unpack(w),x)
    stream=batches(cache)
    probe=next(batches(cache))[0][:,:4]
    m=v=mx.zeros(785104)
    peak=mx.zeros(2)
    kl=[]
    for j in range(2048):
        pair=[next(stream),next(stream)]
        for i,(x,y) in enumerate(pair[::-1] if swap else pair,2*j+1):
            args=() if auto else tuple(map(mx.array,(schedule(i),1-.9**i,1-.999**i)))
            prev=p
            p,m,v,l,s=step(p,m,v,x,y,*args)
            if adjust is not None:
                assert auto
                p,s=adjust(distribution,prev,p,x[:,:4])
            peak=mx.maximum(peak,s)
            mx.async_eval(p,m,v,l,peak)
            if observe is not None and i%16==0:
                observe(distribution,prev,p,x[:,:4],probe)
            if i%64==0:
                # Only previously consumed inputs. No targets or feedback.
                a,b=[np.asarray(distribution(z,probe),dtype=float) for z in (prev,p)]
                assert a.shape==b.shape==(4,64,1024) and min(a.min(),b.min())>0
                for t in (a,b):
                    np.testing.assert_allclose(t.sum(-1),1,atol=1e-5)
                a=a/a.sum(-1,keepdims=True)
                b=b/b.sum(-1,keepdims=True)
                kl.append((a*(np.log(a)-np.log(b))).sum(-1).mean())
                assert np.isfinite(l.item())
    assert len(kl)==64 and min(kl)>=-1e-12 and np.isfinite(kl).all()
    assert max(np.asarray(peak))<=.010001 and (not auto or peak[0].item()<=.003201)
    evaluate=mx.compile(loss)
    scores=[]
    for j in range(128):
        x,y=next(stream)
        scores.append(evaluate(p,x,y).item())
        if j==0:
            assert mx.array_equal(x[1:],y[:-1]).item() and mx.all(x[0]==1015).item()
            pr=distribution(p,x)
            ref=-mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean()
            assert abs(ref.item()-scores[0])<2e-5
    assert np.isfinite(scores).all()
    print("auto",auto,"swap",swap,"peak",np.asarray(peak),"KL median/p95/max",
          np.quantile(kl,[.5,.95,1]),"suffix NLL",np.mean(scores),flush=True)
    return np.asarray(flat(p),dtype=float),np.mean(scores)


def main(data):
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p,decode=build(233,107)
    check(p,lambda w:dict(decode(w),ordered_lookup=mx.array(1.)))
    ordered_check(p,decode,cache)
    verify()
    if sys.argv[2:]==["fisher"]:
        rows=[]
        def observe(fn,w,z,x,probe):
            def probs(p,a):
                q=np.asarray(fn(p,a),dtype=float)
                assert q.shape==(4,64,1024) and q.min()>0
                np.testing.assert_allclose(q.sum(-1),1,atol=1e-5)
                return q/q.sum(-1,keepdims=True)
            def along(t):
                return {k:v+t*(z[k]-v) for k,v in w.items()}
            def kl(a,b):
                return (a*(np.log(a)-np.log(b))).sum(-1).mean()
            def estimate(h):
                # Half the directional Fisher curvature in sqrt probability coordinates.
                delta=np.sqrt(probs(along(h),x))-np.sqrt(probs(along(-h),x))
                return .5*(delta**2).sum(-1).mean()/h**2
            f=estimate(.125)
            scale=min(1.,np.sqrt(.01/max(f,1e-20)))
            a=probs(w,probe)
            rows.append((f,estimate(.0625),kl(probs(w,x),probs(z,x)),
                         kl(a,probs(z,probe)),kl(a,probs(along(scale),probe)),scale))
        _,score=run(cache,True,False,observe)
        assert len(rows)==256 and np.isfinite(rows).all() and np.min(rows)>=-1e-12
        assert abs(score-4.034138016402721)<1e-6
        f,g,on,off,scaled,scale=np.array(rows).T
        np.testing.assert_allclose(np.quantile(off[3::4],[.5,.95,1]),
                                   [.00323466,.01731733,.05046565],atol=1e-7)
        np.testing.assert_allclose(off[scale==1],scaled[scale==1],atol=1e-7)
        print("PASS unchanged R255 replay; finite difference relative p50/p95",
              np.quantile(abs(f-g)/np.maximum(g,1e-12),[.5,.95]))
        print("correlation current/fixed",np.corrcoef([f,on,off])[0,1:],
              "scaled",sum(scale<1),"of",len(rows))
        for name,mask in (("all",f>=0),("first",np.arange(256)<128),("second",np.arange(256)>=128)):
            print(name,"fixed KL median/p95/max original and hypothetical",
                  np.quantile([off[mask],scaled[mask]],[.5,.95,1],axis=1).T,
                  "above .01 before/after",sum(off[mask]>.01),sum(scaled[mask]>.01))
        return
    for auto in (False,True):
        p,a=run(cache,auto,False)
        q,b=run(cache,auto,True)
        print("order relative L2",np.linalg.norm(p-q)/np.linalg.norm(p),
              "max abs",abs(p-q).max(),"absolute NLL shift",abs(b-a),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
