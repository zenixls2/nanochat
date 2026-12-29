"""R104 joint protocol; differentiate through the compact parameterization."""
import sys
from pathlib import Path
import numpy as np
import torch
import mlx.core as mx
from scripts.cfn105_train import check,initial,expand,digest
from scripts.cfn_joint import (verify,independent,mix,objective,adam_update,
                               graphs,transfer,restore,blocks)


@mx.compile
def step(p,m,v,x,y,rows,i):
    a,b,t,_=mix(x,y,rows)
    loss,g=mx.value_and_grad(lambda w:objective(expand(w),a,b,t))(p)
    lr=.00006+.00034*(1-i/3072)
    return loss,*adam_update(p,m,v,g,lr,1-.9**i,1-.999**i)


def main(data,arm,pin):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    check(arm)
    root=data/("r105"+arm)/"exits.npz"
    out=data/("r105"+arm+"joint")
    assert not out.exists() and digest(root)==pin
    bpe=data/"r104full/bpe.json"
    cache=data/"r93control/train.u16"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    p=mx.load(str(root))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in initial(arm).items()}
    tok=restore(bpe)
    examples=independent(tok,(graphs(tok),transfer(tok)),1536).reshape(3072,16,66)
    m={k:mx.zeros_like(v) for k,v in p.items()}
    v=m.copy()
    pending=[]
    print("parent",pin,flush=True)
    for i,(x,_,y) in enumerate(blocks(cache,4096,7168,torch.Generator().manual_seed(104)),1):
        rows=mx.array(examples[i-1])
        if i==1:
            verify(expand(p),x,y,rows)
        loss,p,m,v=step(p,m,v,x,y,rows,mx.array(i,mx.float32))
        mx.async_eval(loss,p,m,v)
        pending.append(loss)
        if len(pending)>4:
            assert np.isfinite(pending.pop(0).item())
        if i%512==0:
            print(i,"mixed loss",loss.item(),flush=True)
    assert i==3072 and all(np.isfinite(l.item()) for l in pending)
    out.mkdir(exist_ok=False)
    path=out/"joint.npz"
    mx.savez(str(path),**p)
    frozen=mx.load(str(path))
    assert frozen.keys()==p.keys() and all(mx.array_equal(frozen[k],v).item() for k,v in p.items())
    print("joint SHA",digest(path),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
