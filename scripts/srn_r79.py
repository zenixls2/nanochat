"""ClimbMix controlled short runs; frozen diagnostics never feed the optimizer."""
import math
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat import srn_tilt as tilt
from nanochat.srn_hybrid import head, nll as mix_loss
from scripts.srn_repr_train import shifted, make, prepare, digest, compare


def checks():
    batch = torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(79))
    x,f,y = shifted(batch)
    for k in (2,4,8):
        p = tilt.init(make(False),k,79)
        p["tilt"] = mx.sin(mx.arange(1024*k).reshape(1024,k)*.17)
        p["out"] = mx.sin(mx.arange(1024).reshape(32,32))*.03
        def explicit(w):
            l,r = tilt.logits(w,x,16)
            return (mx.softmax(l[...,None,:]+w["tilt"].T,-1)*mx.softmax(r,-1)[...,None]).sum(-2)
        prob = tilt.predict(p,x)
        compare(prob,explicit(p),2e-6,1e-5)
        compare(prob.sum(-1),mx.ones(x.shape),2e-6,0)
        compare(prob[:32],tilt.predict(p,mx.concatenate([x[:32],(x[32:]+7)%1015]))[:32],2e-6,0)
        def oracle(w):
            return -mx.log(mx.take_along_axis(explicit(w),y[...,None],axis=-1)).mean()
        ref,g = mx.value_and_grad(oracle)(p)
        v,gg = mx.value_and_grad(tilt.nll)(p,x,f,y,16)
        compare(v,ref,2e-5,0)
        for name in p:
            compare(g[name],gg[name],3e-6,2e-3)
            assert mx.abs(gg[name]).max().item()>0
    print("PASS all K, full branch enumeration, VJP, shift, normalization",flush=True)


def metrics(p,x,y):
    a,b,A = head(p,x,16)
    a,b = mx.softmax(a,-1),mx.softmax(b,-1)
    r = A[...,0,:1]
    z = r*a+(1-r)*b
    def kl(t):
        return (t*(mx.log(t)-mx.log(z))).sum(-1)
    def bits(t):
        return -mx.log(mx.take_along_axis(t,y[...,None],axis=-1)).sum()
    info = (r[...,0]*kl(a)+(1-r[...,0])*kl(b)).sum()
    return mx.stack([bits(t) for t in (z,a,b,(a+b)*.5,(1-r)*a+r*b)]+[info,r.sum()])


def audit(data,val):
    path = data/"r78mix/mix-final.npz"
    assert digest(path)=="14fdd5a4dd9e0717db101b612da30077b629a6537374e785628ac6cb1616eacd"
    p = mx.load(str(path))
    x,f,y = shifted(val[:2])
    ref = metrics(p,x,y)
    compare(ref[0]/y.size,mix_loss(p,x,f,y,16),2e-5,0)
    swapped = dict(p,other=p["out"],out=p["other"],route=-p["route"])
    compare(metrics(swapped,x,y)[:6],ref[mx.array([0,2,1,3,4,5])],.002,1e-5)
    sums = np.zeros(7)
    for batch in val.split(32):
        x,_,y = shifted(batch)
        sums += np.asarray(metrics(p,x,y))
    assert np.isfinite(sums).all()
    bpb = sums[:5]/(262007*math.log(2))
    assert abs(bpb[0]-2.133079)<2e-6
    print("Mix A B equal flipped",bpb,"MI bits",sums[5]/(103680*math.log(2)),
          "mean route",sums[6]/103680,flush=True)


def run(out,cache,val,k,seed):
    opt = tilt.TiltAdam(make(False),k,seed)
    count = sum(v.size for v in opt.params.values())
    assert count<=123000
    @mx.compile
    def loss(p,x,y):
        return tilt.nll(p,x,None,y,16)
    def score(p):
        total = 0.
        for batch in val.split(32):
            x,_,y = shifted(batch)
            total += loss(p,x,y).item()*batch.numel()
        return total/(262007*math.log(2))
    initial = score(opt.params)
    assert abs(initial-3.9571462)<3e-6
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    with cache.open("rb") as f:
        for i,d in enumerate(ds[:1024],1):
            y = torch.from_numpy(np.fromfile(f,"<u2",2048).astype("int64")).view(32,64)
            assert y.max()<1015
            opt.step(shifted(y),d,i)
            if i==64:
                start = time.monotonic()
    rate = 960*2048/(time.monotonic()-start)
    bpb = score(opt.params)
    path = out/f"k{k}-{seed}.npz"
    mx.savez(str(path),**opt.params)
    assert abs(score(mx.load(str(path)))-bpb)<1e-6
    print("tilt",k,seed,count,initial,bpb,"warm",rate,flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    assert mx.default_device().type==mx.gpu
    checks()
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    audit(data,val)
    for seed in (79,80):
        for k in (2,4,8):
            run(out,cache,val,k,seed)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
