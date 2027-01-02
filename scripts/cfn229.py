"""Matched short training screen; no validation access or model export in screen mode."""
import sys
import math
from pathlib import Path
from itertools import islice
import numpy as np
import mlx.core as mx
from scripts.cfn228_rss import digest,base,batches,fit,schedule,optimizer,objective
from scripts.cfn226 import setup,check
from nanochat.cfn_wide import heads,predict


arms={228:None,229:"forget",230:"times",231:"residual",233:None,234:"unit"}
priority={240:"residual",241:"orthogonal",239:"unit",259:"content",
          "branches":"branch_norm","phase":"phase_norm",262:"branch_norm"}


def delayed_decay(i):
    # Preserve the warmup, peak and final rate; compress the cosine tail.
    if i<=512:
        return schedule(i)
    return schedule(512+max(0,i-16384)*(48000-512)/(48000-16384))


def check_decay():
    from nanochat.cfn_grouped import rate
    old=np.array([rate(schedule(i),True) for i in range(1,48001)])
    new=np.array([rate(delayed_decay(i),True) for i in range(1,48001)])
    assert np.array_equal(old[:512],new[:512]) and old[-1]==new[-1]
    assert np.all(new[511:16384]==old.max()) and np.all(np.diff(new[16383:])<0)
    assert np.all(new>=old) and new.max()==old.max()
    print("PASS peak, end, cumulative LR ratio, squared LR ratio",new.max(),new[-1],
          new.sum()/old.sum(),(new@new)/(old@old),flush=True)


def build(n,seed=107):
    if n==272:
        p,_=build(262,seed)
        _,unpack=base(seed)
        rng=np.random.default_rng(seed+272)
        for key in ("src","read","lag","glu","down"):
            a=np.asarray(p[key+"3"])
            p[key+"4"]=mx.array(rng.normal(0,float(a.std()),a.shape).astype("f"))
        for s in "01234":
            width=224 if s=="0" else 256
            a,b=mx.split(p["glu"+s],2,1)
            p["glu"+s]=mx.concatenate([a[:,:width],b[:,:width]],1)
            p["down"+s]=p["down"+s][:width]
        for s in "123":
            del p["clock"+s]
        p["clocks"]=mx.tile(mx.linspace(-4.,1.,12),(4,1))
        def deeper(w):
            z=unpack(w)
            clocks=z.pop("clocks")
            for j,s in enumerate("1234"):
                z["clock"+s]=mx.tile(clocks[j],4).reshape(4,12)
            return dict(z,selective=mx.array(1.),branch_norm=mx.array(1.))
        return p,deeper
    if n==271:
        p,base_decode=build(262,seed)
        def amplified(w):
            z=base_decode(w)
            return dict(z,**{"read"+s:4*z["read"+s] for s in "123"})
        return p,amplified
    if n==270:
        p,base_decode=build(262,seed)
        return p,lambda w:dict(base_decode(w),context_bias=mx.array(1.))
    if n==269:
        p,base_decode=build(262,seed)
        return p,lambda w:dict(base_decode(w),octaves=mx.array(1.))
    if n==268:
        p,base_decode=build(262,seed)
        def six(w):
            z=base_decode(w)
            for s in "123":
                z["clock"+s]=z["clock"+s].reshape(6,8)
            return z
        return p,six
    if n==267:
        p,base_decode=build(262,seed)
        return p,lambda w:dict(base_decode(w),serial_lag=mx.array(1.))
    if n in ("half","double",265):
        p,base_decode=build(262,seed)
        gain=.5 if n=="half" else 2.
        return p,lambda w:dict(base_decode(w),stem_gain=mx.array(gain))
    if n in ("quarter","one"):
        p,base_decode=build(262,seed)
        scale=.25 if n=="quarter" else 1.
        def coupled(w):
            z=base_decode(w)
            z["decoder"]=z["decoder"]+scale*z["E"]
            return z
        return p,coupled
    if n in priority:
        p,base_decode=build(233,seed)
        return p,lambda w:dict(base_decode(w),**{priority[n]:mx.array(1.)})
    p,unpack=setup("r228",lambda:base(seed))
    width={229:360,233:352}.get(n,368)
    rng=np.random.default_rng(229)
    for s in "0123":
        if width==368:
            break
        a,b=mx.split(p["glu"+s],2,1)
        p["glu"+s]=mx.concatenate([a[:,:width],b[:,:width]],1)
        p["down"+s]=p["down"+s][:width]
        if s=="0":
            continue
        src=p["src"+s]
        if n==229:
            v=src[:,128:].reshape(96,4,24)
            f=src[:,32:64].reshape(96,4,8)
            p["src"+s]=mx.concatenate([src[:,:128],mx.concatenate([v,f],2).reshape(96,128)],1)
        else:
            parts=[]
            for a in mx.split(src[:,:128],4,1):
                new=mx.array(rng.normal(0,float(np.asarray(a).std()),(96,4,4)).astype("f"))
                parts.append(mx.concatenate([a.reshape(96,4,8),new],2).reshape(96,48))
            p["src"+s]=mx.concatenate(parts+[src[:,128:]],1)
    def decode(w):
        z=unpack(w)
        if arms[n]:
            z[arms[n]]=mx.array(1.)
        if n==233:
            for s in "123":
                z["clock"+s]=mx.tile(w["clock"+s].reshape(-1),3).reshape(4,12)
        return z
    return p,decode


def verify_gain(p,decode,seed):
    base_p,plain=build(262,seed)
    assert p.keys()==base_p.keys() and all(mx.array_equal(v,base_p[k]).item() for k,v in p.items())
    a,b=plain(p),decode(p)
    assert a.keys()==b.keys()
    for k,v in a.items():
        factor=4 if k in ("read1","read2","read3") else 1
        assert mx.array_equal(v*factor,b[k]).item()
    x=mx.arange(64)[:,None]
    probe=mx.eye(96)
    assert mx.abs(predict(dict(a,other=probe),x)-predict(dict(b,other=probe),x)).max().item()>1e-7
    print("PASS identical R262 initialization and 4x read intervention",flush=True)


def screen(n,cache,factory=build,opt=optimizer,inspect_final=None):
    p,decode=factory(n)
    check(p,decode)
    update,_,_=opt(p)
    def loss(w,x,y):
        return objective(decode(w),x,y)
    @mx.compile
    def step(w,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(loss)(w,x,y)
        return l,*update(w,m,v,g,lr,c1,c2)
    m=v=mx.zeros(785104)
    stream=batches(cache)
    for i,(x,y) in enumerate(islice(stream,4096),1):
        l,p,m,v=step(p,m,v,x,y,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,p,m,v)
    assert i==4096 and math.isfinite(l.item())
    if inspect_final is not None:
        inspect_final(p)
    test=mx.compile(loss)
    values=[]
    for x,y in islice(stream,128):
        values.append(test(p,x,y).item())
        if len(values)==1:
            z=decode(p)
            pr=predict(z,x)
            ref=-mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean().item()
            assert abs(ref-values[-1])<2e-5
            traces=[]
            heads(dict(z,_read_trace=traces),x)
            assert len(traces)==3
            for a in traces:
                h=np.asarray(a,dtype=float)
                assert h.shape==(128,64,64) and not np.triu(h,1).any()
                energy=h*h
                gram=h@h.transpose(0,2,1)
                rank=energy.sum((1,2))**2/(gram**2).sum((1,2))
                row=energy[:,-1]
                print(n,"PR",round(rank.mean(),3),"last effective positions",
                      round(np.mean(row.sum(1)**2/(row**2).sum(1)),3),
                      "older than 16",round(np.mean(row[:,:-16].sum(1)/row.sum(1)),4))
    assert len(values)==128 and np.isfinite(values).all()
    print(n,"suffix NLL",np.mean(values),flush=True)
    return np.array(values)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    jobs={"r236a":(233,107),"r236b":(228,202),"r236c":(233,202)}
    jobs.update(r240=(240,107),r239=(239,107),r259=(259,107),r262=(262,107))
    jobs["r265"]=(265,107)
    jobs["r267"]=(267,107)
    jobs["r268"]=(268,107)
    jobs["r269"]=(269,107)
    jobs["r270"]=(270,107)
    jobs["r271"]=(271,107)
    jobs["r272"]=(272,107)
    jobs["r273"]=(262,107)
    jobs["r274"]=(262,107)
    if out.name in jobs:
        n,seed=jobs[out.name]
        p,decode=build(n,seed)
        if n==271:
            verify_gain(p,decode,seed)
        check(p,decode)
        assert "torch" not in sys.modules
        if seed==202:
            assert not mx.array_equal(p["E"],build(n,107)[0]["E"]).item()
        print("R236",n,seed,flush=True)
        mx.clear_cache()
        delayed=out.name=="r273"
        if delayed:
            check_decay()
        fit(out,p,lambda w,x,y:objective(decode(w),x,y),batches(cache),
            learning_rate=delayed_decay if delayed else schedule,average=out.name=="r274")
        sys.exit(0)
    assert out.name in ("r229screen","r240screen","r261screen","r263screen","r264screen")
    order=arms if out.name=="r229screen" else (233,240,241,239)
    if out.name=="r261screen":
        order=(233,"branches","phase")
    if out.name=="r263screen":
        order=(262,"quarter","one")
        raw,decode=build(262)
        z=decode(raw)
        for n,a in zip(order[1:],(.25,1.)):
            _,transform=build(n)
            d=transform(raw)
            assert all(mx.array_equal(v,d[k]).item() for k,v in z.items() if k!="decoder")
            assert mx.array_equal(d["decoder"],z["decoder"]+a*z["E"]).item()
            grad=mx.grad(lambda w:transform(w)["decoder"].sum())(raw)
            assert mx.all(grad["E"]==a).item() and mx.all(grad["decoder"]==1).item()
        print("PASS decoder coupling and embedding gradients",flush=True)
    if out.name=="r264screen":
        order=(262,"half","double")
    if out.name in ("r240screen","r261screen","r263screen","r264screen"):
        ref=build(233)[0]
        for n in order[1:]:
            raw=build(n)[0]
            assert raw.keys()==ref.keys() and all(mx.array_equal(raw[k],v).item() for k,v in ref.items())
        print("PASS matched R233 initialization",flush=True)
    scores={}
    for n in order:
        scores[n]=screen(n,cache)
        mx.clear_cache()
    for n,v in scores.items():
        control=next(iter(scores))
        print(n,"minus",control,np.mean(v-scores[control]),"better batches",sum(v<scores[control]))
