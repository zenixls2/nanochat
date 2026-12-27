"""Compare normalized latent motion with decoded variation under common histories."""
from pathlib import Path
import sys,time
import numpy as np
import mlx.core as mx
import torch
from nanochat.srn_stopping import forward
from nanochat.srn_exits import layers,commit,project,norm,logprob
from scripts.srn_r83_policy import SHA,verify_policy,causal
from scripts.srn_r83 import check,data_for,shifted,compare,digest


def motion(p,x):
    state = None
    rows = []
    for t in range(0,64,16):
        ids = x[t:t+16]
        for j,(h,diff,slots,tail) in enumerate(layers(p,ids,state,4)):
            r,z = project(p,ids,h,diff)
            prob = (r[...,None]*mx.softmax(z,-1)).sum(-2)
            if j:
                delta = mx.mean((norm(h)-norm(last))**2,-1)**.5
                tv = .5*mx.abs(prob-prev).sum(-1)
                rows.append(mx.stack([delta,tv],-1))
            last,prev = h,prob
        state = commit(state,slots,tail,mx.full((x.shape[1],),3))
    return mx.stack(rows).reshape(4,3,-1,2).transpose(1,0,2,3).reshape(3,-1,2)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    check()
    path = data/"r83full"/"exits.npz"
    controller = data/"r83policy"/"controller.npy"
    assert digest(path)==SHA and digest(controller)=="61771b67d06b2f004e71033ba56549238d46799a8c78fe1cf7d3bdb9ca9bb695"
    p = mx.load(str(path))
    w = mx.array(np.load(controller,allow_pickle=False))[2]
    verify_policy(p)
    causal(p,w)
    gpu = mx.compile(lambda x: forward(p,x,w,resident=True))
    probe = mx.compile(lambda x: motion(p,x))
    x,_,_ = shifted(torch.randint(1015,(1,64),generator=torch.Generator().manual_seed(84)))
    for a,b in zip(gpu(x),forward(p,x,w)):
        compare(a,b,3e-4,2e-5)
    compare(probe(x),motion(p,x),1e-4,1e-4)
    print("PASS resident vs early break and compiled motion",flush=True)
    cache,val = data_for(data,out)
    cache.unlink()
    rows,total,hist = [],0.,np.zeros(4,int)
    for batch in val.split(32):
        x,_,y = shifted(batch)
        r,z,d = gpu(x)
        total -= logprob(r,z,y).sum().item()
        hist += np.bincount(np.array(d).flatten(),minlength=5)[1:]
        rows.append(np.array(probe(x)))
    for j,row in enumerate(np.concatenate(rows,1)):
        assert len(row)==103680 and np.isfinite(row).all()
        print(j+2,"mean normalized RMS,TV",row.mean(0),"corr",np.corrcoef(row.T)[0,1])
    print("resident",total/(np.log(2)*262007),hist)
    for name,f in [("host",lambda x:forward(p,x,w)),("masked",gpu)]+[
        (str(d),mx.compile(lambda x,d=d:forward(p,x,d))) for d in (2,3,4)]:
        times = []
        for row in val[:67]:
            x,_,_ = shifted(row[None])
            mx.eval(x)
            start = time.perf_counter()
            mx.eval(*f(x))
            times.append(1000*(time.perf_counter()-start))
        print(name,"ms",np.median(times[3:]),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
