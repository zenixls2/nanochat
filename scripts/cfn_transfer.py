"""Fisher transfer to eight disjoint groups of previously consumed inputs."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn_autonomous import (build,check,ordered_check,verify,run,
                                    batches,digest)


def probes(cache):
    stream=batches(cache)
    ids=mx.concatenate([next(stream)[0][:,4:8] for _ in range(8)],1)
    assert ids.shape==(64,32) and mx.all(ids[0]==1015).item()
    assert len(np.unique(np.asarray(ids.T),axis=0))==32
    return ids


@mx.compile
def divergence(a,b):
    a=a/a.sum(-1,keepdims=True)
    b=b/b.sum(-1,keepdims=True)
    return (a*(mx.log(a)-mx.log(b))).sum(-1).reshape(8,-1).mean(1)


def fisher(fn,w,z,x):
    def root(t):
        q=fn({k:v+t*(z[k]-v) for k,v in w.items()},x)
        return mx.sqrt(q/q.sum(-1,keepdims=True))
    return 32*mx.square(root(.125)-root(-.125)).sum(-1).mean()


def report(raw,scaled):
    for part in (slice(None),slice(0,128),slice(128,None)):
        a,b=raw[part],scaled[part]
        print("groups p95",np.quantile(a,.95,0),np.quantile(b,.95,0))
        for t in (a,b):
            print("pooled median/p95/max",np.quantile(t,[.5,.95,1]),
                  "above .01",int((t>.01).sum()),"mean excess",np.maximum(t-.01,0).mean())


def feedback(cache,ids):
    from time import monotonic
    from scripts.cfn_autonomous import optimizer
    _,flat,_=optimizer(build(233,107)[0])
    @mx.compile
    def apply(w,z,f):
        alpha=mx.minimum(1.,mx.sqrt(.01/mx.maximum(f,1e-20)))
        new={k:mx.where(alpha==1.,z[k],v+alpha*(z[k]-v)) for k,v in w.items()}
        d=flat(new)-flat(w)
        stats=mx.stack([mx.abs(d).max(),mx.sqrt((d*d).sum()/(flat(w)**2).sum())])
        return new,stats,alpha
    for active in (False,True):
        results=[]
        for swap in (False,True):
            kl=[]
            count=mx.array(0)
            def adjust(fn,w,z,x):
                nonlocal count
                f=fisher(fn,w,z,x)
                new,stats,alpha=apply(w,z,f)
                count=count+(alpha<1.).astype(mx.int32)
                mx.async_eval(count,new,stats)
                return new,stats
            def observe(fn,w,z,x,unused):
                a,b=fn(w,ids),fn(z,ids)
                kl.append(np.asarray(divergence(a,b),dtype=float))
                if len(kl)==1:
                    # Only accepted states enter this diagnostic.
                    assert mx.abs(a.sum(-1)-1).max().item()<1e-5
                    assert mx.abs(b.sum(-1)-1).max().item()<1e-5
            if active:
                p,_=build(233,107)
                z={k:v+.001 for k,v in p.items()}
                for f in (0.,.04):
                    new,stats,alpha=apply(p,z,mx.array(f))
                    expected=1. if f==0 else .5
                    assert abs(alpha.item()-expected)<1e-6
                    np.testing.assert_allclose(np.asarray(flat(new)),np.asarray(flat(p))+
                        expected*(np.asarray(flat(z))-np.asarray(flat(p))),atol=3e-7)
            start=monotonic()
            p,score=run(cache,True,swap,observe,adjust if active else None)
            if not active:
                assert abs(score-(4.045016225427389 if swap else 4.034138016402721))<1e-6
            assert np.shape(kl)==(256,8) and np.isfinite(kl).all() and np.min(kl)>=-1e-7
            print("feedback",active,"swap",swap,"seconds",monotonic()-start,"shrunk",count.item(),
                  "group KL p50/p95/max",np.quantile(kl,[.5,.95,1]),
                  "above .01",int((np.array(kl)>.01).sum()),flush=True)
            results.append((p,score))
        (p,a),(q,b)=results
        print("feedback",active,"order relative L2",np.linalg.norm(p-q)/np.linalg.norm(p),
              "max abs",abs(p-q).max(),"absolute NLL shift",abs(b-a),flush=True)


def main(data):
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p,decode=build(233,107)
    check(p,lambda w:dict(decode(w),ordered_lookup=mx.array(1.)))
    ordered_check(p,decode,cache)
    verify()
    ids=probes(cache)
    if sys.argv[2:]==["feedback"]:
        return feedback(cache,ids)
    rows=[]
    def observe(fn,w,z,x,unused):
        f=fisher(fn,w,z,x)
        scale=mx.minimum(1.,mx.sqrt(.01/mx.maximum(f,1e-20)))
        clipped={k:v+scale*(z[k]-v) for k,v in w.items()}
        a,b,c=[fn(t,ids) for t in (w,z,clipped)]
        r,s=divergence(a,b),divergence(a,c)
        if len(rows) in (0,127,255):
            aa=np.asarray(a,dtype=float)
            aa/=aa.sum(-1,keepdims=True)
            for q,kl in ((b,r),(c,s)):
                bb=np.asarray(q,dtype=float)
                bb/=bb.sum(-1,keepdims=True)
                ref=(aa*np.log(aa/bb)).sum(-1).reshape(8,-1).mean(1)
                np.testing.assert_allclose(np.asarray(kl),ref,atol=3e-7,rtol=1e-4)
        rows.append(np.asarray(mx.concatenate([mx.stack([f,scale]),r,s]),dtype=float))
    _,score=run(cache,True,False,observe)
    assert abs(score-4.034138016402721)<1e-6
    table=np.asarray(rows)
    assert table.shape==(256,18) and np.isfinite(table).all() and table.min()>=-1e-7
    f,scale=table[:,:2].T
    raw,scaled=np.split(table[:,2:],2,axis=1)
    assert (scale<1).sum()==69
    np.testing.assert_allclose(raw[scale==1],scaled[scale==1],atol=3e-7)
    print("PASS unchanged R255 and 69 R256 triggers, FP64 grouped KL")
    print("correlations",np.corrcoef(np.column_stack([f,raw]).T)[0,1:])
    report(raw,scaled)


if __name__=="__main__":
    main(Path(sys.argv[1]))
