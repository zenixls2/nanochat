"""Two-seed R204 FFN release diagnostic. No model files or validation access."""
import gc
import json
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import torch
from scripts import cfn147 as exp
from nanochat import cfn_wide as wide


def checks(mode):
    exp.cf.check(mode,True,False)
    x,_,y=exp.cf.fixture()
    raw=exp.cf.initial(mode)
    rng=np.random.default_rng(209)
    for k in ("out","other","gateproj"):
        raw[k]=mx.array(rng.normal(0,.08,raw[k].shape).astype("f"))
    base=exp.cf.expand(raw,mode)
    for arm,n in [(0,122144),(1,509216),("R104",539344)]:
        if arm=="R104":
            p,f=wide.initial(mode.init_seed),lambda w:w
            for k in ("out","other"):
                p[k]=mx.array(rng.normal(0,.04,p[k].shape).astype("f"))
        else:
            p,f=exp.setup(mode,arm,raw)
            actual=f(p)
            assert actual.keys()==base.keys()
            assert all(mx.array_equal(actual[k],v).item() for k,v in base.items())
            if arm:
                for s in "0123":
                    for prefix in ("glu","down"):
                        k=prefix+s
                        delta=mx.zeros_like(p[k]).at[0,0].add(.125)
                        changed=f(dict(p,**{k:p[k]+delta}))
                        assert mx.sum(changed[k]!=actual[k]).item()==1
        assert sum(a.size for a in p.values())==n and all(a.dtype==mx.float32 for a in p.values())
        pr=wide.predict(f(p),x)
        alt=mx.concatenate([x[:31],(x[31:]+3)%1015])
        exp.cf.compare(pr[:,:31],wide.predict(f(p),alt)[:,:31],6e-6,0)
        def ref(w):
            prob=wide.predict(f(w),x,"scan")
            return -mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).mean()
        a,g=mx.value_and_grad(lambda w:wide.loss(f(w),x,y))(p)
        b,h=mx.value_and_grad(ref)(p)
        exp.cf.compare(a,b,2e-5,0)
        for k in p:
            exp.cf.compare(g[k],h[k],8e-6,3e-3)
            assert mx.abs(g[k]).max().item()>0,k
        print("PASS",mode.init_seed,arm,n,"causal CE and gradients",flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    bpe=data/"r104full/bpe.json"
    assert exp.digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert exp.digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(v)) for v in json.loads(bpe.read_text())])
    assert len(sizes)==1015 and exp.CUT==47488
    idx=np.random.default_rng(209).integers(64,size=(20000,64))
    modes=[]
    for seed in (107,202):
        mode=exp.cf.partition(data,"r204full")
        mode.init_seed=seed
        checks(mode)
        modes.append(mode)
    for mode in modes:
        rows=[]
        for arm in (0,1,"R104"):
            gc.collect()
            mx.clear_cache()
            seed=mode.init_seed
            row=exp.run(mode,arm,cache,sizes,wide_seed=seed if arm=="R104" else None)
            rows.append(row)
            print(seed,arm,"suffix BPB",row[:,0].sum()/row[:,1].sum(),flush=True)
        a=np.stack(rows)
        n=a[0,:,1]
        assert np.all(a[:,:,1]==n) and n.min()>0
        for i,j,label in [(0,2,"R204-R104"),(0,1,"R204-U"),(1,2,"U-R104")]:
            d=a[i,:,0]-a[j,:,0]
            interval=np.quantile(d[idx].sum(1)/n[idx].sum(1),[.0125,.9875])
            print(seed,label,d.sum()/n.sum(),"97.5%",interval,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
