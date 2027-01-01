"""Paired train-only timing of R200 vs its parity-packed Metal map."""
from pathlib import Path
import sys
from time import perf_counter
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn107 as cf
from scripts.srn_r93_control import blocks,digest,schedule
from nanochat.cfn_wide import predict,feed,loss


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    path=data/"r93control/train.u16"
    assert digest(path)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    a,b=[cf.partition(data,"r200") for _ in range(2)]
    b.packed=True
    cf.check(a,True,False)
    p=cf.initial(a)
    assert sum(v.size for v in p.values())==122144
    x,_,y=next(blocks(path,0,1,torch.Generator().manual_seed(83)))
    # Open the initially zero readouts for a nontrivial gradient comparison.
    p.update(out=p["lag0"],other=p["lag1"])
    z,w=[cf.expand(p,m) for m in (a,b)]
    def err(u,v):
        cf.compare(u,v,1e-5,1e-4)
        return mx.abs(u-v).max().item()
    assert "packed" in w
    for s in "0123":
        for k,axis in (("glu",1),("down",0)):
            t=z[k+s]
            wanted=mx.concatenate([t[:,j::2] if axis else t[j::2] for j in range(2)],axis)
            assert err(wanted,w[k+s])<1e-6
        h=z["E"][x.T]
        def back(t):
            return mx.grad(lambda r:mx.sum(feed(t,r,s,r)*h))(h)
        print(s,"input grad max",err(back(z),back(w)))
    prob=predict(w,x)
    assert mx.std(prob).item()>1e-6
    err(prob[:,:32],predict(w,mx.concatenate([x[:32],(x[32:]+1)%1015]))[:,:32])
    (l,g),(r,f)=[mx.value_and_grad(lambda q:loss(cf.expand(q,m),x,y))(p) for m in (a,b)]
    assert g.keys()==f.keys()==p.keys()
    print("PASS max probability, loss, weight gradient",err(predict(z,x),prob),err(l,r),
          max(err(g[k],f[k]) for k in g),flush=True)
    nets=[cf.Grouped(m,True,False) for m in (a,b)]
    steps=[n.build(4) for n in nets]
    times=[]
    batches=blocks(path,0,36*16,torch.Generator().manual_seed(83))
    for j in range(36):
        args=[(*next(batches),mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
              for i in range(j*16+1,j*16+17)]
        mx.eval(args)
        pair=[0.,0.]
        for k in (j%2,1-j%2):
            n=nets[k]
            start=perf_counter()
            for batch in args:
                value,n.params,n.m,n.v=steps[k](n.params,n.m,n.v,*batch)
                mx.async_eval(value,n.params,n.m,n.v)
            mx.eval(value,n.params,n.m,n.v)
            pair[k]=(perf_counter()-start)/16
            assert np.isfinite(value.item())
        if j>=4:
            times.append(pair)
    t=np.array(times)
    ratio=t[:,0]/t[:,1]
    ci=np.median(np.random.default_rng(204).choice(ratio,(10000,len(t))),1)
    print("median ms",1000*np.median(t,0),"median speed ratio",np.median(ratio),
          "paired interval",np.quantile(ci,[.025,.975]),"wins",sum(ratio>1))


if __name__=="__main__":
    data=Path(sys.argv[1])
    if len(sys.argv)==2:
        main(data)
    else:
        out=Path(sys.argv[2])
        assert out.name in ("r204full","r206","r207","r208")
        mode=cf.partition(data,out.name)
        cf.train(data,out,lambda:cf.Grouped(mode,True,False),lambda:cf.check(mode,True,False),
                 48000,lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=cf.shared)
        (out/"head.bits").write_bytes(mode)
