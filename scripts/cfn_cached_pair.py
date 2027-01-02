"""Paired greedy throughput with 16-row projection caches for both models."""
import math
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import mlx.core as mx
from scripts.cfn225_audit import gemma,model,baseline,load,ex,validation,PAIRED
from scripts.cfn229 import build,check
from scripts.cfn_quality import prompts,restore


def gemma_tile(p,x,state,start,end):
    """Keep earlier blocks of already rotated K and normalized V per layer."""
    h=p["E"][x.T[:,start:end]]*math.sqrt(96)
    pos=mx.arange(start,end)
    cache=[]
    for i in range(6):
        s=str(i)
        d=16 if i==5 else 8
        n=2 if i==5 else 4
        angle=pos[:,None]*mx.exp((-2*math.log(1e6 if i==5 else 1e4)/d)*mx.arange(n))
        c,sn=mx.cos(angle),mx.sin(angle)
        def rotate(z):
            a,r=mx.split(z,2,-1)
            u,v=a[...,:n],r[...,:n]
            return mx.concatenate([u*c-v*sn,a[...,n:],v*c+u*sn,r[...,n:]],-1)
        z=(model.norm(h)*p["pre"+s])@p["src"+s]
        z=z.reshape(len(h),end-start,-1,d).transpose(0,2,1,3)
        q=rotate(model.norm(z[:,:4])*p["q"+s])
        k=rotate(model.norm(z[:,4:6])*p["k"+s])
        v=model.norm(z[:,4:] if i==5 else z[:,6:])
        first=0 if i==5 else max(start-15,0)
        if start:
            k=mx.concatenate([state[2*i][:,:,:start],k],2)
            v=mx.concatenate([state[2*i+1][:,:,:start],v],2)
        cache.extend([k,v])
        dist=pos[:,None]-mx.arange(first,end)
        mask=(dist>=0)&(dist<(64 if i==5 else 16))
        y=mx.fast.scaled_dot_product_attention(q,k[:,:,first:],v[:,:,first:],scale=1.,mask=mask)
        h=h+model.norm(y.transpose(0,2,1,3).reshape(len(h),end-start,4*d)@p["out"+s])*p["post"+s]
        g,u=mx.split((model.norm(h)*p["before"+s])@p["gate_up"+s],2,-1)
        a=.5*g*(1+mx.tanh(math.sqrt(2/math.pi)*(g+.044715*g*g*g)))
        h=h+model.norm((a*u)@p["down"+s])*p["after"+s]
    return mx.softmax(30*mx.tanh(((model.norm(h)*p["final"])@p["E"].T)/30),-1),tuple(cache)


def measure(fn,w,reference,p,val,prefixes):
    steps=[]
    for start in range(0,64,16):
        def bind(s):
            @mx.compile
            def run(weights,x,state):
                return fn(weights,x,state,s,s+16)
            return run
        steps.append(bind(start))
    def cached(x):
        state=()
        out=[]
        for step in steps:
            a,state=step(w,x,state)
            out.append(a)
        return mx.concatenate(out,1)
    full=mx.compile(reference)
    peak=flips=0
    bits=[]
    for batch in val.split(32):
        x,_,y=model.shifted(batch)
        assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
        q=cached(x)
        r=full(p,x)
        assert mx.abs(q.sum(-1)-1).max().item()<1e-5
        peak=max(peak,.5*mx.abs(q-r).sum(-1).max().item())
        changed=q.argmax(-1)!=r.argmax(-1)
        count=changed.sum().item()
        if count:
            a,b=np.asarray(q)[np.asarray(changed)],np.asarray(r)[np.asarray(changed)]
            for u,v in zip(a,b):
                i,j=u.argmax(),v.argmax()
                print("changed cached/full IDs",i,j,"margins",u[i]-u[j],v[j]-v[i],flush=True)
        flips+=count
        bits.append(np.asarray(-mx.log2(mx.take_along_axis(q,y.T[...,None],-1)),float))
    assert peak<1e-4 and np.isfinite(np.concatenate(bits)).all()
    print("cached BPB",np.concatenate(bits).sum()/262007,"TV",peak,"flips",flips,flush=True)
    x=x[:,:1]
    a=cached(x)
    for t in (1,15,16,17,31,32,47,48,63):
        alt=mx.concatenate([x[:t],(x[t:]+103)%1015])
        assert mx.abs(a[:,:t]-cached(alt)[:,:t]).max().item()<1e-6
    def advance(s):
        @mx.compile
        def step(weights,x,state,t):
            prob,out=fn(weights,x[:,None],state,s,s+16)
            token=prob[0,t-s].argmax().astype(mx.int32)
            return mx.where(mx.arange(64)==t+1,token,x),out
        return step
    moves=[advance(s) for s in range(0,64,16)]
    def generate(prefix):
        x=mx.array(prefix+[0]*(64-len(prefix)),mx.int32)
        state=()
        start=len(prefix)-1
        for j in range(start//16):
            _,state=steps[j](w,x[:,None],state)
        for t in range(start,start+24):
            x,state=moves[t//16](w,x,() if t<16 else state,mx.array(t))
            mx.async_eval(x,state)
        return x.tolist()
    expected=[]
    for prefix in prefixes:
        seq=generate(prefix)
        t=len(prefix)
        q=full(p,mx.array(seq,mx.int32)[:,None])
        assert seq[:t]==prefix and seq[t:t+24]==q[0,t-1:t+23].argmax(-1).tolist()
        expected.append(seq)
    return generate,expected


def main(data,pin,name):
    mx.set_cache_limit(48<<20)
    assert name in (*PAIRED,"r236a")
    raw,decode=build(233 if name=="r236a" else 262 if name in ("r266","r273","r274") else int(name[1:]))
    check(raw,decode)
    cf=decode(load(data,name,pin,raw))
    path=data.parents[1]/"Gemma4Compare/seed107/exits.npz"
    assert model.digest(path)=="92c68f5b216fec2c72afff6228017fc0ddb72a64cda2ae62e1498e9fccfc0624"
    g=mx.load(str(path))
    assert sum(a.size for a in g.values())==785104 and all(a.dtype==mx.float32 for a in g.values())
    val,_=validation(data)
    tok=restore(data/"r95full/bpe.json")
    prefixes=[[1015]+tok.encode(q) for q in prompts]
    assert len(prefixes)==7 and max(map(len,prefixes))+24<=64
    w=ex.prepare(dict(cf,fused48=mx.array(1.)))
    methods=[measure(gemma_tile,g,gemma,g,val,prefixes),measure(ex.tile,w,baseline,cf,val,prefixes)]
    samples=[]
    for i in range(-4,60):
        pair=[0.,0.]
        for k in (i%2,1-i%2):
            generate,expected=methods[k]
            start=perf_counter()
            seq=generate(prefixes[i%7])
            pair[k]=perf_counter()-start
            assert seq==expected[i%7]
        if i>=0:
            samples.append(pair)
    times=np.array(samples)
    ratios=times[:,0]/times[:,1]
    ids=np.random.default_rng(259).integers(60,size=(10000,60))
    print(name,"ms/token",np.median(times,0)*1000/24,"95%",
          np.quantile(np.median(times[ids],1),[.025,.975],axis=0)*1000/24)
    print("Gemma/CFN tok/s",np.median(24/times,0),"ratio",np.median(ratios),
          "95%",np.quantile(np.median(ratios[ids],1),[.025,.975]),"wins",sum(ratios>1))


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
