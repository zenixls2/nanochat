"""Frozen R140 interventions. Calibration on first 128 training batches only."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn107 as cfn
from scripts.cfn107_audit import load
from scripts.srn_r93_control import digest,blocks
from scripts.srn_r96_paired import validation,report,shifted
from nanochat.cfn_wide import heads,predict


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    mode=cfn.partition(data,"r140")
    assert mode==(data/"r140/head.bits").read_bytes()
    cfn.check(mode,True,False)
    p=load(data,"r140","6c1ea400c548fca800c2e4ff7499ed9f98e1d079665152445afd0272c9960187",cfn.initial(mode))
    assert sum(w.size for w in p.values())==122144
    z=cfn.expand(p,mode)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    total=np.zeros((3,16))
    for x,_,_ in blocks(cache,0,128,torch.Generator().manual_seed(107)):
        trace=[]
        heads(z,x,write_trace=trace)
        k=np.asarray(mx.stack(trace),dtype=float)
        assert k.shape==(3,32,64,16)
        total+=(.5*k[:,:,1:]**4).sum((1,2))
    mu=total/(128*32*63)
    assert np.all((mu>0)&(mu<.5))
    print("per layer cost min mean max",np.stack([mu.min(1),mu.mean(1),mu.max(1)],1))
    def fixed(costs):
        return dict(z,**{"cost"+str(i+1):mx.array(row.astype("f")) for i,row in enumerate(costs)})
    uniform=fixed(np.full_like(mu,1/32))
    matched=fixed(mu)
    cfn.compare(predict(uniform,x),predict(cfn.expand(p,cfn.FixedDecay(mode)),x),2e-5,2e-4)
    for i in range(3):
        alt=mu.copy()
        alt[i]=.45
        assert mx.abs(predict(fixed(alt),x)-predict(matched,x)).max().item()>1e-6
    val,lengths=validation(data)
    bits=[]
    for name,w in [("adaptive",z),("matched",matched),("uniform",uniform)]:
        get=mx.compile(lambda a:predict(w,a))
        x=shifted(val[:3])[0]
        pr=get(x)
        cfn.compare(pr,predict(w,x,"scan"),3e-5,3e-4)
        cfn.compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
        for t in (1,16,49):
            alt=mx.concatenate([x[:t],(x[t:]+47)%1015])
            cfn.compare(pr[:,:t],get(alt)[:,:t],6e-6,0)
        rows=[]
        for x,_,y in map(shifted,val.split(32)):
            rows.append(np.asarray(-mx.log2(mx.take_along_axis(get(x),y.T[...,None],-1)[...,0])))
        b=np.concatenate(rows).astype(float)
        assert b.shape==lengths.shape and np.isfinite(b).all()
        bits.append(b)
        print(name,b.sum()/lengths.sum(),flush=True)
    for label,d in zip(("uniform minus matched","matched minus adaptive"),(bits[2]-bits[1],bits[1]-bits[0])):
        print(label)
        report(d,lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]))
