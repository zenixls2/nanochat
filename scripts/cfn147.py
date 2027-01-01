"""Training-only factorial attribution. No checkpoint loading or saving."""
import gc
import itertools
import json
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn107 as cf
from scripts.srn_r93_control import blocks,digest
from nanochat.cfn_grouped import rate
from nanochat.cfn_wide import predict,loss,adam_update
from nanochat.srn_backprop import schedule


CUT=47488
GROUPS=(("glu","down"),("lag",),("src","read"),("out","other"))
NAMES=("FFN","lag","field","lexical")


def setup(mode,arm,raw):
    expanded=cf.expand(raw,mode)
    free={k for i,prefix in enumerate(GROUPS) if arm&(1<<i)
          for k in raw if k.startswith(prefix)}
    omit=free.copy()
    if arm&8:
        omit.update(("head","E","Eproj"))
        free.add("E")
    # Dead placeholders let the remaining tied maps use the audited expansion.
    dummy={k:mx.zeros_like(raw[k]) for k in omit}
    p={k:v for k,v in raw.items() if k not in omit}
    for k in sorted(free):
        p[k]=mx.array(np.array(expanded[k],copy=True))
    if arm&8:
        p["decoder"]=mx.array(np.array(expanded["E"],copy=True))
        free.add("decoder")
    def unpack(w):
        z=cf.expand({**w,**dummy},mode)
        return {**z,**{k:w[k] for k in free}}
    return p,unpack


def check(mode):
    cf.check(mode,True,False)
    raw=cf.initial(mode)
    mx.random.seed(147)
    for k in ("out","other","gateproj"):
        raw[k]=.12*mx.random.normal(raw[k].shape)
    x,_,y=cf.fixture()
    base=cf.expand(raw,mode)
    for arm in range(16):
        p,f=setup(mode,arm,raw)
        z=f(p)
        for k in base:
            assert mx.array_equal(z[k],base[k]).item(),k
        if arm&8:
            assert mx.array_equal(z["decoder"],base["E"]).item()
        pr=predict(z,x)
        cf.compare(pr,predict(base,x),1e-6,0)
        alt=mx.concatenate([x[:27],(x[27:]+71)%1015])
        cf.compare(pr[:,:27],predict(z,alt)[:,:27],6e-6,0)
        def ref(w):
            return -mx.log(mx.take_along_axis(predict(f(w),x,"scan"),y.T[...,None],-1)).mean()
        a,g=mx.value_and_grad(lambda w:loss(f(w),x,y))(p)
        b,h=mx.value_and_grad(ref)(p)
        cf.compare(a,b,2e-5,0)
        for k in p:
            cf.compare(g[k],h[k],8e-6,3e-3)
            assert mx.abs(g[k]).max().item()>0,k
        n=sum(v.size for v in p.values())
        assert n==122144+sum(v for i,v in enumerate((387072,32256,64512,167936)) if arm&(1<<i)),n
        print("PASS arm",arm,"parameters",n,"initial equivalence, causality, all gradients",flush=True)


def run(mode,arm,cache,sizes,factory=setup,*,wide_seed=None):
    if wide_seed is None:
        p,f=factory(mode,arm,cf.initial(mode))
    else:
        from nanochat.cfn_wide import initial
        assert arm=="R104" and wide_seed in (107,202)
        p,f=initial(wide_seed),lambda w:w
    m={k:mx.zeros_like(a) for k,a in p.items()}
    v=m.copy()
    @mx.compile
    def step(w,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(lambda q:loss(f(q),x,y))(w)
        return l,*adam_update(w,m,v,g,rate(lr,True) if wide_seed is None else .28*lr,c1,c2)
    gen=torch.Generator().manual_seed(107)
    start=time.monotonic()
    pending=None
    for i,(x,_,y) in enumerate(blocks(cache,0,CUT,gen),1):
        l,p,m,v=step(p,m,v,x,y,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,p,m,v)
        if pending is not None:
            assert np.isfinite(pending.item())
        pending=l
    assert i==CUT and np.isfinite(l.item())
    mx.eval(p)
    z=f(p)
    get=mx.compile(lambda a:predict(z,a))
    rows=[]
    for x,_,y in blocks(cache,CUT,48000,gen):
        assert mx.array_equal(x[1:],y[:-1]).item() and mx.all(x[0]==1015).item()
        pr=get(x)
        if not rows:
            cf.compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
            cf.compare(pr,predict(z,x),7e-5,6e-4)
            cf.compare(pr[:,:31],get(mx.concatenate([x[:31],(x[31:]+13)%1015]))[:,:31],6e-6,0)
        bits=-mx.log2(mx.take_along_axis(pr,y.T[...,None],-1)).sum().item()
        rows.append([bits,sizes[np.asarray(y)].sum()])
    a=np.array(rows)
    assert a.shape==(512,2) and np.isfinite(a).all()
    print("finished arm",arm,"seconds",time.monotonic()-start,flush=True)
    return a.reshape(64,8,2).sum(1)


def report(rows):
    assert np.all(rows[:,:,1]==rows[0,:,1])
    idx=np.random.default_rng(147).integers(64,size=(10000,64))
    def estimate(d,alpha=.05):
        n=rows[0,:,1]
        return d.sum()/n.sum(),np.quantile(d[idx].sum(1)/n[idx].sum(1),[alpha/2,1-alpha/2])
    b=rows[:,:,0]
    print("training suffix only; positive = reduction in bits per byte")
    print("all",*estimate(b[0]-b[15]))
    phi=np.zeros((4,64))
    for order in itertools.permutations(range(4)):
        mask=0
        for i in order:
            new=mask|(1<<i)
            phi[i]+=(b[mask]-b[new])/24
            mask=new
    np.testing.assert_allclose(phi.sum(0),b[0]-b[15],atol=1e-8)
    for i,name in enumerate(NAMES):
        flag=1<<i
        print(name,"alone",*estimate(b[0]-b[flag],.05/8),
              "last",*estimate(b[15^flag]-b[15],.05/8),"Shapley",*estimate(phi[i]))
    for i,j in itertools.combinations(range(4),2):
        a,c=1<<i,1<<j
        d=np.mean([b[m|a]+b[m|c]-b[m]-b[m|a|c] for m in range(16) if not m&(a|c)],0)
        print("complementarity",NAMES[i],NAMES[j],*estimate(d))


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    mode=cf.partition(data,"r140")
    cache=data/"r93control/train.u16"
    bpe=data/"r104full/bpe.json"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(v)) for v in json.loads(bpe.read_text())])
    assert len(sizes)==1015 and 512<CUT<48000 and cache.stat().st_size>=48000*4096
    check(mode)
    rows=[]
    for arm in range(16):
        rows.append(run(mode,arm,cache,sizes))
        gc.collect()
        mx.clear_cache()
    report(np.stack(rows))


if __name__=="__main__":
    main(Path(sys.argv[1]))
