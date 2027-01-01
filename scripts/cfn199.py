"""Paired FP32 warmup replay. No validation, checkpoint loading or export."""
from pathlib import Path
import sys
import numpy as np
import torch
import mlx.core as mx
from scripts import cfn107 as cf
from scripts.srn_r93_control import digest, blocks, schedule


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    path=data/"r93control/train.u16"
    assert digest(path)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    a,b=[cf.partition(data,n) for n in ("r161","r197")]
    assert a==b and not b.independent
    for m in (a,b):
        cf.check(m,True,False)
    nets=[cf.Grouped(m,True,False) for m in (a,b)]
    steps=[n.build(4) for n in nets]
    def folded():
        return {k:v+b.down_base[k] if k in b.down_base else v
                for k,v in nets[1].params.items()}
    def diff(x,y):
        assert x.keys()==y.keys()
        return mx.stack([mx.max(mx.abs(x[k]-y[k])) for k in x]).max().item()
    assert diff(nets[0].params,folded())==0
    first={}
    for i,(x,d,y) in enumerate(blocks(path,0,512,torch.Generator().manual_seed(83)),1):
        losses=[]
        for n,step in zip(nets,steps):
            l,n.params,n.m,n.v=step(n.params,n.m,n.v,x,d,y,mx.array(schedule(i)),
                                    mx.array(1-.9**i),mx.array(1-.999**i))
            mx.eval(l,n.params,n.m,n.v)
            losses.append(l.item())
        p,q=nets
        errors=dict(loss=abs(losses[0]-losses[1]),folded=diff(p.params,folded()),
                    first_moment=diff(p.m,q.m))
        assert np.isfinite(list(errors.values())).all()
        for k,v in errors.items():
            if v:
                first.setdefault(k,i)
        if i==1:
            assert max(errors.values())<1e-6
        if i&(i-1)==0:
            z,w=cf.expand(p.params,a),cf.expand(q.params,b)
            local=cf.expand(folded(),a)
            keys=b.down_base.keys()
            down=lambda t:{k:t[k] for k in keys}
            drift=diff(down(z),down(w))
            roundoff=diff(down(local),down(w))
            assert roundoff<1e-6
            print(i,errors,"down",drift,"same-state roundoff",roundoff,flush=True)
    print("first nonzero step",first,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
