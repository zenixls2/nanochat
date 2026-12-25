"""Matched 512-step R69 pilot. No checkpoint or label inputs to predictions."""
import sys
import time
from pathlib import Path
import torch
import mlx.core as mx
import numpy as np
from nanochat.srn_row import Row, mark, protected
from nanochat.srn_geometric import Geometric
from scripts.srn_r69_checks import verify
from scripts.srn_geometric_train import score, pair, prepare, digest


MODES = ("batch","quadratic","protected")


def check():
    verify(mark)
    for L in (1,4):
        n = torch.tensor([[0.,2.,50.],[1.,3.,1.]],dtype=torch.double)
        m = n.flip(1)
        h = torch.tensor([[12.],[0.]],dtype=torch.double)
        d = protected(n,m,L,h)
        gain = (n+.5)*d-(m+.5)*torch.expm1(L*d)/L-h*d.square()/2
        assert gain.min()>=-1e-12
        assert (n-m-(m+.5)*torch.expm1(L*d)-h*d).abs().max()<.002
    y = torch.tensor([[1,2,5,2,6,1],[7,8,9,5,4,3]])
    x,_ = pair(y,1015)
    old = Geometric().expected(y)
    for mode in MODES:
        a = Row(mode)
        p = a.predict(x)
        altered = x.clone()
        altered[:,3:] = 211
        torch.testing.assert_close(a.predict(altered)[:,:3],p[:,:3])
        stats = a.expected(y,depth_loss=True)
        torch.testing.assert_close(stats[-1],-p.gather(2,y[...,None]).log().mean())
        for s,t in zip(stats[:-1],old,strict=True):
            torch.testing.assert_close(s,t,atol=2e-5,rtol=3e-5)
        for i,j in ((3,5),(4,6),(10,11)):
            torch.testing.assert_close(stats[i].sum(1),stats[j].sum(1))
        torch.testing.assert_close(stats[8].sum(0),stats[10].sum(1))
        a.learn(y,0)
        assert (a.predict(x)-p).abs().max()>1e-7
        if mode=="quadratic":
            # Compare with the center of an explicit discounted sum of bounds.
            b = Row(mode)
            s2 = a.expected(y.flip(0).flip(1))
            H1 = stats[3].double().sum(1,keepdim=True)*2
            H2 = s2[3].double().sum(1,keepdim=True)*2
            center = (.99*(H1*b.b.double().log()+stats[3]-stats[5])+
                      H2*a.b.double().log()+s2[3]-s2[5])/(.99*H1+H2)
            a.learn(y.flip(0).flip(1),1)
            torch.testing.assert_close(a.b,center.softmax(1).float(),atol=2e-7,rtol=1e-4)
        clone = Row(mode)
        clone.load_state_dict(a.state_dict())
        for net in (a,clone):
            net.learn(y,2)
        torch.testing.assert_close(a.predict(x),clone.predict(x))
        print("PASS finite marks, exposure, causal, likelihood, updates, resume",mode,flush=True)


@torch.no_grad()
def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    check()
    if out.name=="r69check":
        return
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    train = torch.from_numpy(np.fromfile(cache,dtype="<u2",count=512*2048).astype("int64")).view(512,32,64)
    assert train.max()<bos
    cache.unlink()
    for mode in MODES:
        model = Row(mode)
        start = time.monotonic()
        for step,y in enumerate(train):
            model.learn(y,step)
        elapsed = time.monotonic()-start
        result = score(model,val,True)
        path = out/f"{mode}.pt"
        torch.save(model.state_dict(),path)
        copy = Row(mode)
        copy.load_state_dict(torch.load(path,weights_only=True))
        assert abs(score(copy,val)["bpb"]-result["bpb"])<1e-7
        print(mode,elapsed,result,digest(path),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
