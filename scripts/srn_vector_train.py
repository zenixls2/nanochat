"""Matched R72 shard run with preflight and best/final replay."""
import hashlib
import json
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_vector import Vector,Local
from nanochat.srn_nested import future
from scripts.srn_geometric_train import prepare,digest,score,pair


def fresh(width):
    net = Vector(width)
    weights = dict(net.state_dict())
    assert not weights.pop("history").count_nonzero()
    sha = hashlib.sha256()
    for name,w in sorted(weights.items()):
        sha.update(name.encode()+w.numpy().tobytes())
    assert sha.hexdigest()=="86b804a44db3887dc502ab77cf72a69612f41ddcf76f4ec1dde037f70221f87c"
    return net


def check(width):
    m = fresh(width)
    y = torch.tensor([[1,3,8,1,9],[8,2,2,7,5]])
    x,_ = pair(y,1015)
    ref = Local("deep")
    assert m.width==ref.width==32 and m.vector_width==width
    torch.testing.assert_close(m.predict(x),ref.predict(x))
    torch.testing.assert_close(m.expected(y),ref.expected(y),atol=1e-4,rtol=1e-4)
    m.accept.copy_(.5+.23*torch.sin(torch.arange(m.accept.numel()).view_as(m.accept)))
    changed = x.clone()
    changed[:,3:] = 47
    p = m.predict(x)
    torch.testing.assert_close(m.predict(changed)[:,:3],p[:,:3])
    torch.testing.assert_close(m.predict(x[:,:3]),p[:,:3])
    prior = m.pi.reshape(5,16).sum(0).expand(*x.shape,16)
    trace = list(m.vector_trace(x,prior,3))
    assert trace[-1][0].shape==(*x.shape,16,width)
    if width==32:
        vectors = trace[-1][0].reshape(-1,8,4)
        assert ((vectors[:,1:]-vectors[:,:-1]).abs().amax((0,2))>1e-5).all()
        narrow = fresh(4)
        torch.testing.assert_close(narrow.features(x),m.features(x))
        narrow.load_state_dict(m.state_dict())
        assert (narrow.predict(x)-p).abs().max()>1e-6
    kernels = list(m.layers(x,torch,3))
    a,b,c = [row[0][-1,0] for row in kernels]
    assert (a@b@c-c@b@a).abs().max()>1e-6
    for (_,mass),(op,h,_) in zip(trace,kernels,strict=True):
        assert h.min()<0<h.max() and op.min()>0
        torch.testing.assert_close(mass.sum(-1),torch.ones_like(mass[...,0]))
    paths = torch.einsum("i,ij,jk,kl->ijkl",prior[0,-1],a,b,c)
    torch.testing.assert_close(paths.sum((0,1,2)),trace[-1][1][0,-1])
    for d in (0,1,3,8,16):
        m.forced = d
        stats = m.expected(y,depth_loss=True)
        torch.testing.assert_close(stats[-1],-m.predict(x).gather(2,y[...,None]).log().mean())
        torch.testing.assert_close(stats[12].sum(),torch.tensor(float(d*y.numel())))
        torch.testing.assert_close(stats[10].sum(1),stats[11].sum(1))
    z = torch.arange(1024)
    probs = m.predict(torch.stack([torch.full_like(z,1015),z],1)).double()
    torch.testing.assert_close(future(m,[None]),probs[0,0]@probs[:,1],atol=1e-7,rtol=2e-5)
    m.learn(y,0,16)
    assert (m.predict(x)-p).abs().max()>1e-7
    clone = fresh(width)
    clone.load_state_dict(m.state_dict())
    torch.testing.assert_close(m.predict(x),clone.predict(x))
    print("PASS R72 baseline, ordered paths, conservation, causal prefix, loss, full gap, update, replay",flush=True)


@torch.no_grad()
def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    width = 32 if out.name in ("r72wide","r72widecheck") else 4
    print("R72 width",width,flush=True)
    check(width)
    if out.name in ("r72check","r72widecheck"):
        return
    assert out.name in ("r72full","r72wide")
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    assert cache.stat().st_size//4096==48397
    m = fresh(width)
    (out/"config.json").write_text(json.dumps(dict(width=width,sites=16,depth=16)))
    initial = score(m,val)["bpb"]
    assert abs(initial-3.9834580060090694)<2e-6
    print("PASS matched step 0",initial,flush=True)
    depths = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58))
    best,elapsed = float("inf"),0.
    with cache.open("rb") as f:
        for i,d in enumerate(depths.tolist(),1):
            y = torch.from_numpy(np.fromfile(f,dtype="<u2",count=2048).astype("int64")).view(32,64)
            assert y.max()<bos
            start = time.monotonic()
            m.learn(y,i-1,d)
            elapsed += time.monotonic()-start
            if i in (256,1024,48397) or i%8192==0:
                m.forced = 16
                line = dict(step=i,train_s=elapsed,**score(m,val,i==48397))
                print(line,flush=True)
                with (out/"curve.jsonl").open("a") as log:
                    print(json.dumps(line),file=log)
                for name in (["best","latest"] if line["bpb"]<best else ["latest"]):
                    tmp = out/"tmp.pt"
                    torch.save(m.state_dict(),tmp)
                    tmp.replace(out/(name+".pt"))
                best = min(best,line["bpb"])
    (out/"latest.pt").replace(out/"final.pt")
    for name,expected in (("best",best),("final",line["bpb"])):
        net = fresh(json.loads((out/"config.json").read_text())["width"])
        path = out/(name+".pt")
        net.load_state_dict(torch.load(path,weights_only=True))
        assert abs(score(net,val)["bpb"]-expected)<1e-7
        print("PASS replay",name,digest(path),flush=True)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
