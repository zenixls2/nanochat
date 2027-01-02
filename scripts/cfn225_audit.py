"""Frozen three-way comparison with the local Gemma4Compare seed107 model."""
from pathlib import Path
import math
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn225 as model
from scripts.cfn107_audit import load
from scripts.srn_r96_paired import validation, report
from nanochat import cfn_exact as ex
from nanochat.cfn_wide import predict as baseline


def gemma(p,x):
    # Independent implementation of Gemma4Compare/run.py for a frozen control.
    def rms(x,scale=1.):
        return model.norm(x)*scale
    t,b=x.shape
    h=p["E"][x.T]*math.sqrt(96)
    dist=mx.arange(t)[:,None]-mx.arange(t)
    for i in range(6):
        s=str(i)
        d=16 if i==5 else 8
        n=d//8 if i==5 else d//2
        angle=mx.arange(t)[:,None]*mx.exp((-2*math.log(1e6 if i==5 else 1e4)/d)*mx.arange(n))
        c,sn=mx.cos(angle),mx.sin(angle)
        def rotate(z):
            a,r=mx.split(z,2,-1)
            u,v=a[...,:n],r[...,:n]
            return mx.concatenate([u*c-v*sn,a[...,n:],v*c+u*sn,r[...,n:]],-1)
        z=rms(h,p["pre"+s])@p["src"+s]
        z=z.reshape(b,t,-1,d).transpose(0,2,1,3)
        q=rotate(rms(z[:,:4],p["q"+s]))
        k=rotate(rms(z[:,4:6],p["k"+s]))
        v=rms(z[:,4:] if i==5 else z[:,6:])
        mask=(dist>=0)&(dist<(64 if i==5 else 16))
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=1.,mask=mask)
        h=h+rms(y.transpose(0,2,1,3).reshape(b,t,4*d)@p["out"+s],p["post"+s])
        g,u=mx.split(rms(h,p["before"+s])@p["gate_up"+s],2,-1)
        a=.5*g*(1+mx.tanh(math.sqrt(2/math.pi)*(g+.044715*g*g*g)))
        h=h+rms((a*u)@p["down"+s],p["after"+s])
    return mx.softmax(30*mx.tanh((rms(h,p["final"])@p["E"].T)/30),-1)


def paired_decode(data,cf,g):
    from time import perf_counter
    from scripts.cfn_quality import prompts,restore
    tok=restore(data/"r95full/bpe.json")
    prefixes=[[1015]+tok.encode(q) for q in prompts]
    assert len(prefixes)==7 and max(map(len,prefixes))+24<=64
    def runner(fn,w):
        @mx.compile
        def step(p,x,i):
            pred=fn(p,x[:,None])[0,i-1].argmax().astype(mx.int32)
            return mx.where(mx.arange(64)==i,pred,x)
        def generate(prefix):
            x=mx.array(prefix+[0]*(64-len(prefix)),mx.int32)
            for i in range(len(prefix),len(prefix)+24):
                x=step(w,x,mx.array(i,mx.int32))
            return x.tolist()
        verify=mx.compile(fn)
        expected=[]
        for prefix in prefixes:
            seq=generate(prefix)
            assert seq[:len(prefix)]==prefix
            x=mx.array(seq,mx.int32)[:,None]
            q=verify(w,x)[0]
            start=len(prefix)
            assert q[start-1:start+23].argmax(-1).tolist()==seq[start:start+24]
            clipped=fn(w,x[:start])[0,-1]
            assert mx.abs(clipped-q[start-1]).max().item()<1e-4
            expected.append(seq)
        return generate,expected
    methods=[runner(gemma,g),runner(baseline,cf)]
    times=[]
    for i in range(-4,60):
        j=i%7
        pair=[0.,0.]
        for k in (i%2,1-i%2):
            generate,expected=methods[k]
            start=perf_counter()
            out=generate(prefixes[j])
            pair[k]=perf_counter()-start
            assert out==expected[j]
        if i>=0:
            times.append(pair)
    t=np.asarray(times)
    ratio=t[:,0]/t[:,1]
    idx=np.random.default_rng(259).integers(60,size=(10000,60))
    print("PASS greedy replay + cropped prefix; no cache Gemma/CFN tok/s",np.median(24/t,axis=0),
          "paired speedup",np.median(ratio),"95%",np.quantile(np.median(ratio[idx],1),[.025,.975]),
          "wins",sum(ratio>1),flush=True)


def main(data,pin,name="r225",second=None):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    if name=="r225":
        template=model.initial()
        model.check(template)
        decode=lambda w:w
        fn=model.predict
    else:
        from scripts import cfn226
        if name in ("r239","r240","r259","r262","r265","r266","r267","r268","r269","r270","r271"):
            from scripts.cfn229 import build
            template,decode=build(262 if name=="r266" else int(name[1:]))
        elif name in ("r236a","r236c"):
            from scripts.cfn229 import build
            seed=107 if name=="r236a" else 202
            template,decode=build(233,seed)
        else:
            template,decode=cfn226.setup("r228" if name=="r228rss" else name)
        cfn226.check(template,decode)
        fn=baseline
    p=load(data,name,pin,template)
    archive=data/name/"weights.cfnl2"
    blob=ex.archive(p)
    if not archive.exists():
        archive.write_bytes(blob)
    assert archive.read_bytes()==blob
    restored=ex.unpack(archive.read_bytes())
    assert restored.keys()==p.keys()
    assert all(mx.array_equal(v.view(mx.uint32),restored[k].view(mx.uint32)).item() for k,v in p.items())
    print("PASS CFNL2",len(blob),model.digest(archive),flush=True)
    source=data/"r224audit/r212.cfnl2"
    assert model.digest(source)=="39919d0e2566725aaa2740381f441a64089e74760271c4bdca7c9546c7f26f51"
    w=ex.load(source)
    path=data.parents[1]/"Gemma4Compare/seed107/exits.npz"
    assert model.digest(path)=="92c68f5b216fec2c72afff6228017fc0ddb72a64cda2ae62e1498e9fccfc0624"
    g=mx.load(str(path))
    assert sum(v.size for v in g.values())==785104 and all(v.dtype==mx.float32 for v in g.values())
    val,lengths=validation(data)
    def measure(fn,weights,original=None):
        run=mx.compile(fn)
        x=model.shifted(val[:2])[0]
        a=run(weights,x)
        for t in (1,16,31,48,63):
            alt=mx.concatenate([x[:t],(x[t:]+17)%1015])
            assert mx.abs(run(weights,alt)[:,:t]-a[:,:t]).max().item()<1e-5
        assert mx.abs(a-run(dict(weights,E=mx.zeros_like(weights["E"])),x)).max().item()>1e-5
        rows=[]
        for batch in val.split(32):
            x,_,y=model.shifted(batch)
            assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
            q=run(weights,x)
            if original is not None:
                assert mx.array_equal(q.view(mx.uint32),run(original,x).view(mx.uint32)).item()
            assert mx.abs(q.sum(-1)-1).max().item()<1e-5
            rows.append(np.asarray(-mx.log2(mx.take_along_axis(q,y.T[...,None],-1)[...,0])))
        bits=np.concatenate(rows).astype(float)
        assert bits.shape==lengths.shape and np.isfinite(bits).all()
        return bits
    a=measure(fn,decode(restored),decode(p))
    b=measure(baseline,w)
    c=measure(gemma,g)
    assert abs(b.sum()/262007-1.8558402965244465)<2e-6
    assert abs(c.sum()/262007-1.832233657)<2e-6
    print("PASS 106168320 probabilities compared as uint32; BPB",name,"/R224/Gemma",*[z.sum()/262007 for z in (a,b,c)])
    for label,z in (("R224",b),("Gemma",c)):
        print(name,"minus",label)
        report(a-z,lengths)
    if name in ("r259","r262","r265","r266","r267","r268","r269","r270","r271"):
        assert second
        paired_decode(data,decode(restored),g)
    if second:
        control={"r227":"r226","r228":"r227","r228rss":"r228","r236a":"r228rss","r236c":"r236b",
                 "r239":"r236a","r240":"r236a","r259":"r236a","r262":"r236a",
                 "r265":"r262","r266":"r262","r267":"r262","r268":"r262","r269":"r262","r270":"r262","r271":"r262"}[name]
        if control=="r262":
            template,decode=build(262)
        elif control=="r236a":
            template,decode=build(233)
        elif name in ("r236a","r236c"):
            template,decode=build(228,seed)
        else:
            template,decode=cfn226.setup(control)
        cfn226.check(template,decode)
        orig=load(data,control,second,template)
        recovered=ex.unpack(ex.archive(orig))
        assert all(mx.array_equal(v.view(mx.uint32),recovered[k].view(mx.uint32)).item() for k,v in orig.items())
        single=measure(baseline,decode(recovered),decode(orig))
        print(name,"minus",control,"control BPB",single.sum()/262007)
        report(a-single,lengths)
        if name in ("r228rss","r236a","r236c","r239","r240"):
            from FalconCompare import run as falcon
            path=falcon.OUT/"exits.npz"
            assert model.digest(path)=="59d0644f864cd3d38dabb3e81fc9432e52826965ab2d30d939da866257ffe271"
            f=mx.load(str(path))
            falcon.check(f)
            ref=measure(lambda w,x:mx.softmax(falcon.logits(w,x),-1),f)
            assert abs(ref.sum()/262007-1.8607121158799014)<2e-6
            print(control,"minus Falcon Mini")
            report(single-ref,lengths)
            print(name,"minus Falcon Mini")
            report(a-ref,lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
