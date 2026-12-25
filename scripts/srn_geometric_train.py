"""R68G full shard runner: fresh weights, no historic SRN updates."""
import json
import sys
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_geometric import Geometric
from nanochat.srn_nested import future
from scripts.srn_climb import prepare,digest
from scripts.srn_mac import pair


def check(arm):
    m = Geometric(arm)
    m.accept.copy_(torch.linspace(.2,.8,m.accept.numel()).reshape_as(m.accept))
    y = torch.tensor([[1,2,8,1,7],[4,9,2,2,5]])
    x,_ = pair(y,1015)
    p = m.predict(x)
    changed = x.clone()
    changed[:,3:] = 88
    torch.testing.assert_close(m.predict(changed)[:,:3],p[:,:3])
    raw,c,d = m.outer()
    ref = lambda a: torch.linalg.solve(2*torch.eye(a.size(-1),dtype=torch.double)-a.double(),a.double())
    torch.testing.assert_close(d.double(),ref(raw),atol=2e-7,rtol=2e-5)
    h = m.memory_rows(x)
    a = (.875*torch.eye(16)+.125*(m.query@h))*m.accept[x][:,:,None,:]
    a = a/a.sum(-1,keepdim=True)
    torch.testing.assert_close(m.reads(x).double(),ref(a),atol=1e-6,rtol=2e-5)
    stats = m.expected(y,depth_loss=True)
    torch.testing.assert_close(stats[-1],-p.gather(2,y[...,None]).log().mean())
    torch.testing.assert_close(stats[3].sum(),torch.tensor(float(y.numel())))
    torch.testing.assert_close(stats[3].sum(1),stats[5].sum(1))
    torch.testing.assert_close(stats[10].sum(),stats[11].sum())
    # Independent explicit marked-edge series for the outer operator.
    w = m.edge_counts.reshape_as(raw).double()/d.double()
    u = torch.eye(len(raw),dtype=torch.double)
    total = torch.zeros_like(u)
    for _ in range(48):
        total += .5*u
        u = .5*u@raw.double()
    marked = 2*raw.double()*(total.T@w@total.T)
    torch.testing.assert_close(m.marked().reshape_as(raw).double(),marked,atol=1e-6,rtol=2e-5)
    if arm!="base":
        m.edge_counts = m.marked()
        t,s,extra = m.split()
        torch.testing.assert_close(t.sum()+extra[1].sum(),marked.sum().float())
        torch.testing.assert_close(s.sum()+(extra[2].sum() if arm=="write" else 0),marked.sum().float())
    # One-position inner posterior: check accepted/rejected totals against
    # a separate solve, including dependence on the observed site likelihood.
    e = torch.linspace(.01,.9,16)
    _,aux = m.inner(x[:1,:1],mx.array(e.numpy()).reshape(1,1,16))
    f = m.pi.reshape(5,16).sum(0).double()
    b = ref(a[0,0])
    left = f/(f@b@e.double())
    entrance = left*(b@e.double())
    final,counts = m.credit(mx.array(entrance.float().numpy()[None]),aux)
    torch.testing.assert_close(torch.tensor(np.array(final[0])).double(),(left@b)*e,atol=2e-6,rtol=2e-5)
    c0 = (torch.eye(16)+b)/2
    accepted = 2*(left@c0)[:,None]*a[0,0].double()*(c0@e.double())[None,:]
    proposal = .875*torch.eye(16)+.125*(m.query@h[0,0])
    acc = m.accept[1015]
    rejected = (accepted.sum(1)/(proposal@acc))[:,None]*proposal*(1-acc)
    for target,got in zip((accepted,rejected),counts[-2:],strict=True):
        torch.testing.assert_close(torch.tensor(np.array(got[1015])).double(),target.sum(0),atol=2e-6,rtol=2e-5)
    m.learn(y,0)
    assert (m.predict(x)-p).abs().max()>1e-7
    # Repeated calls at identical weights must not depend on stored statistics.
    other = Geometric(arm)
    other.load_state_dict(m.state_dict())
    for model in (m,other):
        model.learn(y,1)
    torch.testing.assert_close(m.predict(x),other.predict(x))
    z = torch.arange(1024)
    paths = torch.stack([torch.full_like(z,1015),z],1)
    q = m.predict(paths).double()
    torch.testing.assert_close(future(m,[None]),q[0,0]@q[:,1],atol=1e-7,rtol=2e-5)
    print("PASS geometric inner/outer, count credit, no EMA, causal, gap",arm,flush=True)


def score(m,val,remote=False):
    bits = delta = tv = 0.
    for y in val.split(16):
        x,_ = pair(y,1015)
        p = m.predict(x)
        assert torch.isfinite(p).all() and p.min()>0
        torch.testing.assert_close(p.sum(-1),torch.ones_like(y,dtype=p.dtype),atol=1e-4,rtol=0)
        loss = -p.gather(2,y[...,None]).double().log2()
        bits += loss.sum().item()
        if remote:
            changed = x.clone()
            changed[:,1:17] = x[:,1:17].roll(1,0)
            q = m.predict(changed)[:,48:]
            tv += (p[:,48:]-q).abs().sum().item()/2
            delta += (-q.gather(2,y[:,48:,None]).double().log2()-loss[:,48:]).sum().item()
    return dict(bpb=bits/262007,remote_bits=delta/(16*len(val)) if remote else None,
                remote_tv=tv/(16*len(val)) if remote else None)


def fit(arm,cache,val,out):
    m = Geometric(arm)
    start = time.monotonic()
    with cache.open("rb") as f:
        for i in range(1,48398):
            y = torch.from_numpy(np.fromfile(f,dtype="<u2",count=2048).astype("int64")).view(32,64)
            assert y.max()<1015
            m.learn(y,i-1)
            if i in (1024,48397) or i%8192==0:
                result = score(m,val,i==48397)
                entry = dict(arm=arm,step=i,elapsed=time.monotonic()-start,
                             scalars=sum(b.numel() for b in m.buffers()),**result)
                if arm!="base":
                    entry["route"] = m.mix[:,1].tolist()
                print(entry,flush=True)
                with (out/"curve.jsonl").open("a") as log:
                    print(json.dumps(entry),file=log)
                tmp = out/"tmp.pt"
                torch.save(m.state_dict(),tmp)
                tmp.replace(out/f"{arm}.pt")
    clone = Geometric(arm)
    clone.load_state_dict(torch.load(out/f"{arm}.pt",weights_only=True))
    assert abs(score(clone,val)["bpb"]-result["bpb"])<1e-7
    print("PASS replay",arm,digest(out/f"{arm}.pt"),flush=True)


@torch.no_grad()
def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    arms = ("base","shared","write")
    for arm in arms:
        check(arm)
    if out.name=="r68gcheck":
        return
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    assert cache.stat().st_size//4096==48397
    for arm in arms:
        fit(arm,cache,val,out)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
