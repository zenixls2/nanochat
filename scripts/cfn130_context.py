"""Suffix-only counterfactuals on fixed training rows, without fitting."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import torch
from scripts import cfn107 as small, cfn_r104 as wide
from scripts.cfn107_audit import load
from scripts.srn_r93_control import blocks,digest,compare


def main(data):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(2)
    wide.check()
    small.check(*small.config("r115"))
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    a=load(data,"r104full","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8",wide.initial())
    b=load(data,"r115","a9d61e3e55c53bc4dcc1fc029829c27cfc49ae18948d73ae3bde1b230ec311dc",small.initial("walsh"))
    lengths=(7,16,32,64)
    def reader(z):
        return mx.compile(lambda x:wide.predict(z,x)[:,-1])
    results=[]
    for name,z in (("R104",a),("R115",small.expand(b,"walsh"))):
        get=reader(z)
        rows=[]
        for i in range(0,48000,125):
            x,_,y=next(blocks(cache,i,i+1,torch.Generator().manual_seed(83)))
            assert mx.array_equal(x[1:],y[:-1]).item() and (np.asarray(x[0])==1015).all()
            costs=[]
            for n in lengths:
                context=x[-n:]
                prob=get(context)
                if i==0:
                    compare(prob.sum(-1),mx.ones((32,)),6e-6,0)
                    compare(prob,wide.predict(z,context,"scan")[:,-1],5e-5,5e-4)
                    # Suffix contains only prior tokens. Earlier tokens cannot survive a reset.
                    alt=mx.concatenate([(x[:-n]+43)%1015,context]) if n<64 else x
                    compare(prob,get(alt[-n:]),1e-7,0)
                costs.append(-mx.log2(prob[mx.arange(32),y[-1]]))
            rows.append(np.asarray(mx.stack(costs,1)).astype(float))
        bits=np.stack(rows)
        assert bits.shape==(384,32,4) and np.isfinite(bits).all()
        print("PASS suffix reset, scan, shift",name,"mean bits per final token",lengths,bits.mean((0,1)))
        results.append(bits.mean(1))
    gap=results[1]-results[0]
    parts=np.column_stack([gap[:,0],np.diff(gap,axis=1)])
    np.testing.assert_allclose(parts.sum(1),gap[:,-1])
    ids=np.random.default_rng(130).integers(384,size=(4000,384))
    print("R115 minus R104",gap.mean(0))
    print("gap at 7, increments 7->16,16->32,32->64",parts.mean(0))
    print("paired batch bootstrap 95%",np.quantile(parts[ids].mean(1),[.025,.975],axis=0))


if __name__=="__main__":
    main(Path(sys.argv[1]))
