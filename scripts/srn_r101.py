"""Measure frozen source replay; include dense projection setup in arithmetic."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import mlx.core as mx
from scripts.srn_r100d import (model,integrity,validation,shifted,digest,exact,
                               pack,unpack,replay,forward,LastState)
from nanochat.srn_laststate import Sources


def main(data,sha):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    path = data/"r98full/exits.npz"
    assert digest(path)==sha
    p = mx.load(str(path))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in model().params.items()}
    integrity(p,("base","decoder","sidecar","direct"))
    mx.eval(p)
    start = perf_counter()
    src = Sources(p)
    mx.eval(*src.stem,src.kv)
    print("setup ms",1000*(perf_counter()-start),"bytes",sum(v.nbytes for v in src.stem))

    def inspect(p,t,c,h,b,k,v):
        exact(h,unpack(c)[0])
        exact(b,unpack(c)[1])
        a,d,_ = replay(p,t,c,src.kv)
        exact(a,k)
        exact(d,v)

    def predict(x,arm=2,check=False):
        state = (None if arm==0 else LastState("decoder") if arm==1 else
                 src.cache(p,inspect if check else None,joined=arm==3))
        r,z = forward(p,x,cache_state=state)
        return (r[...,None]*mx.softmax(z,-1)).sum(-2)

    # Exercise every token identity without the validation set.
    x = mx.arange(1024).reshape(16,64).T
    exact(predict(x,2,True),predict(x,0))
    exact(predict(x,3),predict(x,0))
    compiled = [mx.compile(lambda x,arm=i: predict(x,arm)) for i in range(4)]
    for f in compiled:
        exact(f(x),compiled[0](x))
    for i in (7,16,38,55):
        exact(predict(x)[:,:i],predict(mx.concatenate([x[:i],(x[i:]+7)%1024]))[:,:i])
        exact(compiled[3](x)[:,:i],compiled[3](mx.concatenate([x[:i],(x[i:]+7)%1024]))[:,:i])
    print("PASS all IDs, KV, causal prefix, original outputs",flush=True)
    val,_ = validation(data)
    loss = compiled_loss = 0.
    for batch in val.split(32):
        x,_,y = shifted(batch)
        a = predict(x,2,True)
        exact(a,predict(x,0))
        exact(a,predict(x,3))
        ref = compiled[0](x)
        for f in compiled[1:]:
            exact(ref,f(x))
        compiled_loss += np.asarray(-mx.log2(mx.take_along_axis(ref,y.T[...,None],-1))).sum(dtype=float)
        loss += np.asarray(-mx.log2(mx.take_along_axis(a,y.T[...,None],-1))).sum(dtype=float)
    print("all words matched BPB",loss/262007,flush=True)
    print("compiled within-backend BPB",compiled_loss/262007)
    assert abs(loss/262007-2.136146)<2e-6
    for size in (1,32):
        x,_,_ = shifted(val[:size])
        ref = predict(x,0)
        for arm in range(4):
            exact(ref,predict(x,arm))
            exact(compiled[0](x),compiled[arm](x))
        for use_compile in (False,True):
            timings = [[],[],[],[]]
            for j in range(40):
                for arm in np.roll(np.arange(4),j):
                    start = perf_counter()
                    mx.eval(compiled[arm](x) if use_compile else predict(x,arm))
                    timings[arm].append((perf_counter()-start)*1000)
            print("batch",size,"compiled",use_compile,"median ms R98/R100D/R101/join",np.median(timings,axis=1))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
