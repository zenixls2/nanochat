"""Finish the WikiText stream once. The midpoint stores both Adam moments."""
import hashlib
import math
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from scripts.cfn_wiki import TRAIN,VAL,COUNT,tokens,digest,restore,cfn,load
from nanochat.cfn_grouped import rate,adam_update

TOTAL=237596088
MID=34000
STEPS=math.ceil((TOTAL-COUNT)/2048)
PREFIX="386e7df7074efeb941c78a0cbf7c1c05d8bbe113c57a3fda70d1acdc9e1093ff"
W1="d609b46d7f19ee3c9035fe9a30e9049bc389ac632765b7bcde25caf82659c484"


def stream(data,tok,start,stop):
    paths=[data/f"wt103raw{i}.parquet" for i in range(2)]
    assert tuple(map(digest,paths))==TRAIN and VAL not in TRAIN
    prefix=hashlib.sha256()
    full=hashlib.sha256()
    n=0
    buf=np.empty(0,dtype="<u2")
    for path in paths:
        for ids in tokens(path,tok):
            end=n+len(ids)
            if n<COUNT:
                prefix.update(ids[:COUNT-n].tobytes())
                if end>=COUNT:
                    assert prefix.hexdigest()==PREFIX
                    print("PASS exact W1 prefix",COUNT,flush=True)
            full.update(ids.tobytes())
            if end>start and n<stop:
                buf=np.concatenate([buf,ids[max(0,start-n):stop-n]])
                k=len(buf)//2048*2048
                for row in buf[:k].reshape(-1,2048):
                    yield row
                buf=buf[k:].copy()
            n=end
            if n>=stop and stop<TOTAL:
                assert not len(buf)
                return
    assert n==stop==TOTAL
    print("PASS train stream",n,full.hexdigest(),flush=True)
    if len(buf):
        yield buf


def batch(row,pad=0):
    y=np.full(2048,pad,dtype="i")
    y[:len(row)]=row
    y=y.reshape(32,64).T
    x=np.empty_like(y)
    x[0],x[1:]=1015,y[:-1]
    assert np.array_equal(y.T.ravel()[:len(row)],row)
    return mx.array(x),mx.array(y)


def tail_loss(p,row,pad=0):
    x,y=batch(row,pad)
    pr=cfn.predict(cfn.expand(p,"xor8"),x)
    chosen=mx.take_along_axis(pr,y.T[...,None],-1).reshape(-1)
    return -mx.log(chosen[:len(row)]).mean()


def train(data,tok,cfg,pin):
    assert cfg==("xor8",True,False)
    net=cfn.Grouped(*cfg)
    out=data/"r122epoch"
    if pin:
        path=out/"mid.npz"
        assert digest(path)==pin
        state=mx.load(str(path))
        for name in ("params","m","v"):
            d=getattr(net,name)
            for k in d:
                a=state.pop(name+"/"+k)
                assert a.shape==d[k].shape and a.dtype==mx.float32
                d[k]=a
        assert not state
        first,last=MID,STEPS
    else:
        net.params=load(data,"r122wiki",W1,net.params)
        first,last=0,MID
    assert not (out/("exits.npz" if pin else "mid.npz")).exists()
    def lr(i):
        return schedule(i if i<=512 else 512+(i-512)*(48000-512)/(STEPS-512))
    from nanochat.srn_backprop import schedule
    assert abs(rate(lr(512),True)-.0032)<1e-9 and lr(STEPS)==schedule(48000)
    start,stop=COUNT+first*2048,min(TOTAL,COUNT+last*2048)
    print("suffix range",start,stop,"updates",first+1,last,flush=True)
    step=net.build(4)
    t=time.monotonic()
    prior=None
    seen=start
    for i,row in enumerate(stream(data,tok,start,stop),first+1):
        assert i<=last and len(row)==min(2048,stop-seen)
        seen+=len(row)
        args=mx.array(lr(i)),mx.array(1-.9**i),mx.array(1-.999**i)
        if len(row)==2048:
            x,y=batch(row)
            if i==first+1:
                assert np.array_equal(np.asarray(x[1:]),np.asarray(y[:-1]))
                cfn.compare(cfn.objective(net.params,x,y,cfg[0]),tail_loss(net.params,row),3e-5,0)
            loss,net.params,net.m,net.v=step(net.params,net.m,net.v,x,mx.array(0),y,*args)
        else:
            assert i==STEPS and len(row)==1464
            loss,g=mx.value_and_grad(lambda w:tail_loss(w,row))(net.params)
            alt,h=mx.value_and_grad(lambda w:tail_loss(w,row,99))(net.params)
            cfn.compare(loss,alt,1e-6,0)
            for k in g:
                cfn.compare(g[k],h[k],1e-6,1e-5)
            print("PASS tail padding loss and gradient intervention",len(row),flush=True)
            net.params,net.m,net.v=adam_update(net.params,net.m,net.v,g,rate(args[0],True),*args[1:])
        mx.async_eval(loss,net.params,net.m,net.v)
        if prior is not None:
            assert math.isfinite(prior.item())
        prior=loss
        if i%4000==0 or i==last:
            print(i,seen,"NLL",loss.item(),"elapsed including streaming",time.monotonic()-t,flush=True)
    assert i==last and seen==stop and math.isfinite(loss.item())
    out.mkdir(exist_ok=True)
    path=out/("exits.npz" if pin else "mid.npz")
    state=net.params if pin else {name+"/"+k:v for name in ("params","m","v")
                                 for k,v in getattr(net,name).items()}
    assert all(np.isfinite(np.asarray(a)).all() for a in state.values())
    mx.savez(str(path),**state)
    reload=mx.load(str(path))
    assert all(mx.array_equal(v,reload[k]).item() for k,v in state.items())
    print(path.name,digest(path),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    data=Path(sys.argv[1])
    bpe=data/"r104full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    cfg=cfn.config("r122")
    cfn.check(*cfg)
    train(data,restore(bpe),cfg,sys.argv[2] if len(sys.argv)>2 else None)
