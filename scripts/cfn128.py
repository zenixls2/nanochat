"""Offline partition of frozen training losses. Group labels never enter predict."""
from pathlib import Path
import sys
import json
import numpy as np
import mlx.core as mx
import torch
from scripts import cfn107 as small, cfn_r104 as wide
from scripts.cfn107_audit import load
from scripts.srn_r93_control import blocks,digest,compare


def main(data,frequency=False):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(2)
    wide.check()
    small.check(*small.config("r115"))
    cache=data/"r93control/train.u16"
    bpe=data/"r104full/bpe.json"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(v)) for v in json.loads(bpe.read_text())])
    a=load(data,"r104full","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8",wide.initial())
    b=load(data,"r115","a9d61e3e55c53bc4dcc1fc029829c27cfc49ae18948d73ae3bde1b230ec311dc",small.initial("walsh"))
    models=[a,small.expand(b,"walsh")]
    if frequency:
        mode=small.partition(data,"r133")
        assert mode==(data/"r133/head.bits").read_bytes()
        small.check(mode,True,False)
        c=load(data,"r133","fbdd432412ea5a3ebbd4381f03c0991dae4a5feaf4e43607404092ea3c8a7306",small.initial(mode))
        models.append(small.expand(c,mode))
    def reader(z):
        return mx.compile(lambda x:wide.predict(z,x))
    readers=list(map(reader,models))
    rows=[]
    for start in range(0,48000,750):
        x,_,y=next(blocks(cache,start,start+1,torch.Generator().manual_seed(83)))
        assert (np.asarray(x[0])==1015).all() and mx.array_equal(x[1:],y[:-1]).item()
        losses=[]
        for z,get in zip(models,readers):
            pr=get(x)
            bits=-mx.log2(mx.take_along_axis(pr,y.T[...,None],-1)[...,0])
            if not start:
                compare(pr.sum(-1),mx.ones_like(bits),6e-6,0)
                compare(pr[:,:31],get(mx.concatenate([x[:31],(x[31:]+47)%1015]))[:,:31],6e-6,0)
                compare(bits.mean()*np.log(2.).item(),wide.loss(z,x,y),2e-5,0)
            losses.append(np.asarray(bits).astype(float))
        rows.append((np.asarray(y.T),*losses))
    y,base,test,*extra=map(np.concatenate,zip(*rows))
    assert y.size==131072 and np.isfinite(base+test).all()
    print("PASS frozen train only, shifted CE, normalization and future intervention")
    delta=test-base
    length=sizes[y]
    if frequency:
        new,=extra
        assert np.isfinite(new).all()
        head=np.unpackbits(np.frombuffer(mode,np.uint8)).astype(bool)
        prev=np.pad(y[:,:-1],((0,0),(1,0)),constant_values=1015)
        for name,loss in [("R115",test),("R104",base)]:
            gap=new-loss
            print("R133 minus",name,"train BPB",gap.sum()/length.sum())
            for tag,flag in [("input",head[prev]),("target",head[y])]:
                parts=[gap[m].sum()/length.sum() for m in (flag,~flag)]
                np.testing.assert_allclose(sum(parts),gap.sum()/length.sum())
                print(tag,"head share",flag.mean(),"head and tail BPB contributions",*parts)
        return
    pos=np.broadcast_to(np.arange(64),y.shape)
    lag=pos[:,:,None]-np.arange(64)
    nearest=np.where((lag>0)&(y[:,:,None]==y[:,None,:]),lag,65).min(-1)
    print("train sample BPB R104 R115",base.sum()/length.sum(),test.sum()/length.sum())
    for label,groups in [("position",pos//16),("token bytes",np.minimum(length,4)),
                         ("previous occurrence",np.where(nearest<=7,"local",np.where(nearest<=63,"remote","new")))]:
        total=0.
        for g in np.unique(groups):
            mask=groups==g
            total+=delta[mask].sum()
            print(label,g,"tokens",mask.sum(),"delta bits/token",delta[mask].mean(),
                  "contribution BPB",delta[mask].sum()/length.sum())
        np.testing.assert_allclose(total,delta.sum())


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:]==["frequency"])
