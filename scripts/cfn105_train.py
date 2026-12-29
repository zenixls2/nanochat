"""R105 fixed endpoints on the same verified training byte stream."""
from pathlib import Path
import sys
import mlx.core as mx
import torch
from scripts.cfn_r104 import score,shifted,compare,predict
from scripts.srn_r93_control import train,digest
from scripts.srn_r96_paired import validation
from nanochat.cfn_compact import Compact,initial,configs,dct,expand,objective


def check(arm):
    p=initial(arm)
    count=sum(v.size for v in p.values())
    assert count<=configs[arm][-1],count
    x,_,y=shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(105)))
    d=configs[arm][0]
    if arm=="s":
        h=dct(d)
        compare(h@h.T,mx.eye(d),2e-6,0)
    mx.random.seed(105)
    for k in ("out","other","gateproj"):
        p[k]=.04*mx.random.normal(p[k].shape)
    z=expand(p)
    pr=predict(z,x)
    compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
    compare(pr,predict(z,x,"scan"),5e-6,1e-4)
    for cut in (1,7,29,51):
        alt=mx.concatenate([x[:cut],(x[cut:]+47)%1015])
        compare(pr[:,:cut],predict(z,alt)[:,:cut],5e-6,0)
    assert mx.max(mx.abs(pr-predict(z,x,"static"))).item()>1e-7
    def reference(w):
        return -mx.log(mx.take_along_axis(predict(expand(w),x,"scan"),y.T[...,None],-1)).mean()
    a,g=mx.value_and_grad(objective)(p,x,y)
    b,h=mx.value_and_grad(reference)(p)
    compare(a,b,2e-5,0)
    for k in p:
        compare(g[k],h[k],8e-6,3e-3)
        assert mx.abs(g[k]).max().item()>0,k
    print("PASS R105 causal scan, phase intervention, all factor gradients",arm,count,flush=True)


def shared(data,out):
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    val,_=validation(data)
    out.mkdir(exist_ok=False)
    (out/"train.u16").symlink_to(cache.resolve())
    print("PASS pinned training replay and separate validation",val.numel(),262007,flush=True)
    return out/"train.u16",val


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    arm=out.name[-1]
    train(data,out,lambda:Compact(arm),lambda:check(arm),48000,
          lambda p,*args:score(expand(p),*args),prepare_data=shared)
