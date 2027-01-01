"""Paired pre-update training loss, no validation or saved weights."""
import json
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn107 as cf
from scripts.srn_r93_control import blocks,digest
from nanochat.cfn_grouped import Grouped,objective,rate
from nanochat.cfn_wide import predict,adam_update
from nanochat.srn_backprop import schedule


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    bpe=data/"r104full/bpe.json"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(v)) for v in json.loads(bpe.read_text())])
    assert len(sizes)==1015 and sizes.min()>0
    mode=cf.partition(data,"r140")
    cf.check(mode,True,False)
    net=Grouped(mode,True)
    base=net.build(3)
    keys={s+str(i) for s in ("glu","down") for i in range(4)}
    assert keys<=net.params.keys() and sum(v.size for v in net.params.values())==122144

    @mx.compile
    def double(p,m,v,x,unused,y,lr,c1,c2):
        l,g=mx.value_and_grad(lambda w:objective(w,x,y,mode))(p)
        eta=rate(lr,True)
        new,first,second=adam_update(p,m,v,g,eta,c1,c2)
        for k in keys:
            delta=first[k]/c1/(mx.sqrt(second[k]/c2)+1e-8)
            new[k]=p[k]-2*eta*delta
        return l,new,first,second

    def run(state,start,end,rng,step):
        gen=torch.Generator().set_state(rng)
        rows=[]
        pending=None
        for i,batch in enumerate(blocks(cache,start,end,gen),start+1):
            x,_,y=batch
            args=(*batch,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            l,*nxt=step(*state,*args)
            mx.async_eval(l,nxt)
            if i==40001:
                assert mx.array_equal(x[1:],y[:-1]).item() and mx.all(x[0]==1015).item()
                pr=predict(cf.expand(state[0],mode),x)
                ref=-mx.log(mx.take_along_axis(pr,y.T[...,None],-1)).mean()
                cf.compare(l,ref,2e-5,0)
                if step is double:
                    loss,*control=base(*state,*args)
                    cf.compare(l,loss,2e-5,0)
                    for k,w in state[0].items():
                        for j in (1,2):
                            cf.compare(nxt[j][k],control[j][k],1e-6,1e-5)
                        ratio=2 if k in keys else 1
                        cf.compare(nxt[0][k]-w,ratio*(control[0][k]-w),1e-6,1e-4)
                    assert all(mx.abs(nxt[0][k]-control[0][k]).max().item()>1e-6 for k in keys)
                    print("PASS identical branch point, pre-update CE, FFN-only doubled step",flush=True)
            if pending is not None:
                assert np.isfinite(pending.item())
            if i>43904:
                rows.append((l.item()*2048/np.log(2),sizes[np.asarray(y)].sum()))
            state,pending=nxt,l
        assert i==end and np.isfinite(l.item())
        mx.eval(state)
        return state,gen.get_state(),np.asarray(rows)

    # MLX steps return new arrays; neither branch mutates the common state.
    root,rng,_=run((net.params,net.m,net.v),0,40000,torch.Generator().manual_seed(107).get_state(),base)
    _,r,a=run(root,40000,48000,rng,base)
    _,s,b=run(root,40000,48000,rng,double)
    assert torch.equal(r,s) and a.shape==b.shape==(4096,2) and np.array_equal(a[:,1],b[:,1])
    d=(a[:,0]-b[:,0]).reshape(64,64).sum(1)
    n=a[:,1].reshape(64,64).sum(1)
    idx=np.random.default_rng(162).integers(64,size=(10000,64))
    ci=np.quantile(d[idx].sum(1)/n[idx].sum(1),[.025,.975])
    print("training only bytes",n.sum(),"1x",a[:,0].sum()/n.sum(),"2x",b[:,0].sum()/n.sum(),
          "reduction",d.sum()/n.sum(),"95%",ci,"positive blocks",(d>0).sum())


if __name__=="__main__":
    main(Path(sys.argv[1]))
