"""Calibrate from reserved training windows and evaluate true cache rollouts."""
import sys
from pathlib import Path
import time
import numpy as np
import torch
import mlx.core as mx
from nanochat.srn_stopping import examples, fit, forward, logprob
from nanochat.srn_lastkv import head
from scripts.srn_r83 import check, data_for, shifted, compare, digest

SHA = "32bc2522a4c81ed50595ec16c504632443224916233e6548bacfd7ae3b740225"
PRICES = (0.,.001,.005,.01,.02)


def verify_policy(p):
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(830)))
    f,l = examples(p,x,y,mx.full((4,3),3))
    alt,_ = examples(p,x,(y+1)%1015,mx.full((4,3),3))
    compare(f,alt,0,0)
    for d in range(1,5):
        coeff = np.zeros((3,f.shape[-1]),np.float32)
        coeff[:,0] = -1
        coeff[:d-1,0] = 1
        a,b,j = forward(p,x,mx.array(coeff))
        assert (j==d).all().item()
        r,z = head(p,x,d)
        compare(a,r.transpose(1,0,2),1e-4,1e-5)
        compare(b,z.transpose(1,0,2,3),3e-4,2e-5)
    print("PASS forced policy vs independent R81 1-4, label-independent features",flush=True)


def causal(p,w):
    x,_,_ = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(831)))
    a,b,j = forward(p,x,w)
    for t in (1,17,33,49):
        alt = mx.concatenate([x[:t],(x[t:]+1)%1015])
        r,z,d = forward(p,alt,w)
        compare(j[:t//16+1],d[:t//16+1],0,0)
        compare(b[:,:t],z[:,:t],1e-5,1e-6)
    for i in range(3):
        r,z,d = forward(p,x[:,i:i+1],w)
        compare(j[:,i:i+1],d,0,0)
        compare(a[i:i+1],r,1e-4,1e-5)
        compare(b[i:i+1],z,3e-4,2e-5)


def evaluate(p,val,w):
    hist = np.zeros(4,int)
    total = 0.
    for batch in val.split(32):
        x,_,y = shifted(batch)
        r,z,d = forward(p,x,w)
        total -= logprob(r,z,y).sum().item()
        hist += np.bincount(np.array(d).flatten(),minlength=5)[1:]
    assert np.isfinite(total) and hist.sum()==6480
    # Eager single-sequence prefill with physical early break. Include GPU sync.
    times = []
    for row in val[:35]:
        x,_,_ = shifted(row[None])
        start = time.perf_counter()
        mx.eval(*forward(p,x,w))
        times.append(1e3*(time.perf_counter()-start))
    return total/(np.log(2)*262007),hist.tolist(),hist@np.arange(1,5)/6480,np.median(times[3:])


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    check()
    path = data/"r83full"/"exits.npz"
    assert digest(path)==SHA
    p = mx.load(str(path))
    verify_policy(p)
    cache,val = data_for(data,out)
    rng = np.random.default_rng(830)
    cal = mx.compile(lambda x,y,d: examples(p,x,y,d))
    xs,ys = [],[]
    with cache.open("rb") as stream:
        stream.seek(48000*2048*2)
        for _ in range(397):
            batch = torch.from_numpy(np.fromfile(stream,"<u2",2048).astype("int64")).view(32,64)
            assert batch.max()<1015
            x,_,y = shifted(batch)
            d = rng.choice([1,2,3,4],(4,32),p=[.05,.15,.45,.35]).astype("int32")
            a,b = cal(x,y,mx.array(d))
            xs.append(np.array(a))
            ys.append(np.array(b))
    cache.unlink()
    x,y = np.concatenate(xs),np.concatenate(ys)
    assert len(x)==50816 and np.isfinite(y).all()
    weights = np.stack([fit(x,y,c) for c in PRICES])
    assert np.isfinite(weights).all()
    np.save(out/"controller.npy",weights,allow_pickle=False)
    w = mx.array(np.load(out/"controller.npy",allow_pickle=False))
    for i in range(len(PRICES)):
        causal(p,w[i])
    print("PASS all first-row decisions, batch vs early break, calibration rows",len(x),flush=True)
    for d in (1,2,3,4):
        print("fixed",d,*evaluate(p,val,d),flush=True)
    for i,c in enumerate(PRICES):
        print("price",c,*evaluate(p,val,w[i]),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
