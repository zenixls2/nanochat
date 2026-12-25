"""R68 baseline replay, frozen interventions, and paired ClimbMix updates."""
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mlx.core as mx
from nanochat.srn_conditional import Conditional
from nanochat.srn_residual import Residual
from nanochat.srn_nested import Nested,future
from scripts.srn_adaptive import run
from scripts.srn_climb import prepare,digest
from scripts.srn_mac import pair
from scripts.srn_deep import check


def original():
    m = Residual(1024,16,5,64,1015,tilt=True)
    m.running_loss = torch.zeros(4)
    return m


def equal(a,b,*,metal=False):
    if isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True):
            equal(x,y,metal=metal)
    else:
        torch.testing.assert_close(a,b,rtol=2e-5 if metal else 0,atol=2e-7 if metal else 0)


def preflight(weights,arm):
    ref = original()
    ref.load_state_dict(weights)
    m = Nested()
    m.load_state_dict(weights)
    y = torch.randint(1015,(3,12),generator=torch.Generator().manual_seed(68))
    x,_ = pair(y,1015)
    aa = ab = None
    for i,d in enumerate((0,1,8,16)):
        equal(run(m,x,16)[0],run(ref,x,16)[0])
        ref.forced = m.forced = d
        counts = Conditional.expected(ref,y)
        # MLX scatter-adds can sum repeated IDs in different orders. Check
        # E numerically; isolate M with the exact same count bits.
        equal(counts,Conditional.expected(m,y),metal=True)
        identical = [v.clone() for v in counts]
        del ref.forced,m.forced
        aa = ref.update(counts,aa,i)
        ab = m.update(identical,ab,i)
        equal(aa,ab)
        equal(list(ref.buffers()),list(m.buffers()))
    variant = Nested(arm)
    variant.load_state_dict(weights,strict=arm=="base")
    if arm!="base":
        variant.mix[:,0],variant.mix[:,1] = 1.,0.
        base = Nested()
        base.load_state_dict(weights)
        equal(run(variant,x,16)[0],run(base,x,16)[0])
        variant.mix[:,0],variant.mix[:,1] = .75,.25
        a,b = variant.terms()
        torch.testing.assert_close((a+b).sum((2,3)),torch.ones(5,16))
        variant.forced = 8
        stats = Conditional.expected(variant,y)
        del variant.forced
        t,s,extra = variant.split()
        total = torch.tensor(33.)
        torch.testing.assert_close(extra[0].sum(),total)
        torch.testing.assert_close(t.sum()+extra[1].sum(),total)
        torch.testing.assert_close(s.sum()+(extra[2].sum() if arm=="write" else 0),total)
        torch.testing.assert_close(stats[1],variant.edge_counts.sum(2))
        variant.learn(y,8,None,0)
    p = run(variant,x,16)[0]
    changed = x.clone()
    changed[:,6:] = 11
    torch.testing.assert_close(run(variant,changed,16)[0][:,:6],p[:,:6])
    perturbed = copy.deepcopy(variant)
    perturbed.b.fill_(1/1024)
    assert (run(perturbed,x,16)[0]-p).abs().max()>.0001
    # Independent direct sum over the first missing token and a known suffix.
    raw = torch.zeros(1024,dtype=torch.float64)
    for v in torch.arange(1024).split(32):
        z = torch.stack([torch.full_like(v,1015),v,torch.full_like(v,7)],1)
        q = run(variant,z,16)[0].double()
        raw += (q[:,0].gather(1,v[:,None])*q[:,1,7,None]*q[:,2]).sum(0)
    torch.testing.assert_close(future(variant,[None,7]),raw/raw.sum(),atol=1e-8,rtol=1e-5)
    print("PASS exact base forward, numerical E, exact same-count EMA and weights; causal, intervention, gap",arm,flush=True)


def score(m,val,d=16,remote=False):
    bits = tail = tv = 0.
    for y in val.split(16):
        x,_ = pair(y,m.bos)
        p = run(m,x,d)[0]
        assert torch.isfinite(p).all() and p.min()>0
        torch.testing.assert_close(p.sum(-1),torch.ones_like(y,dtype=p.dtype),atol=1e-4,rtol=0)
        loss = -p.gather(2,y[...,None]).double().log2()
        bits += loss.sum().item()
        if remote:
            # Derangement within each batch; unchanged BOS and last 32+ inputs.
            changed = x.clone()
            changed[:,1:17] = x[:,1:17].roll(1,0)
            q = run(m,changed,d)[0][:,48:]
            tv += (p[:,48:]-q).abs().sum().item()/2
            tail += (-q.gather(2,y[:,48:,None]).double().log2()-loss[:,48:]).sum().item()
    return dict(bpb=bits/262007,remote_bits_per_token=tail/(16*len(val)) if remote else None,
                remote_tv=tv/(16*len(val)) if remote else None)


def audit(weights,val):
    m = Nested()
    m.load_state_dict(weights)
    baseline = score(m,val,remote=True)
    assert abs(baseline["bpb"]-2.7707708906976363)<1e-6
    print("PASS baseline BPB replay",baseline,flush=True)
    for label in ("one","no_history","no_accept","no_residual","identity","no_trace"):
        v = copy.deepcopy(m)
        if label=="no_history":
            v.memory_rows = lambda x: v.value[x][:,:,None,:].expand(-1,-1,4,-1)
        if label=="no_accept":
            v.accept.fill_(.5)
        if label=="no_residual":
            v.alpha = 1.
        if label=="identity":
            v.alpha = 0.
            v.accept.fill_(.5)
        if label=="no_trace":
            v.gate[-2:].fill_(1)
        print(label,score(v,val,1 if label in ("one","identity") else 16),flush=True)


def fit(arm,cache,val,out):
    m = Nested(arm)
    assert sum(b.numel() for b in m.buffers())<=123000
    depths = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58))
    avg = None
    start = time.monotonic()
    with cache.open("rb") as f:
        for i,depth in enumerate(depths.tolist(),1):
            y = torch.from_numpy(np.fromfile(f,dtype="<u2",count=2048).astype("int64")).view(32,64)
            assert y.max()<1015
            avg = m.learn(y,depth,avg,i-1)
            if i in (1024,48397) or i%8192==0:
                result = score(m,val,remote=i==48397)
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
                if arm=="base" and i in (1024,48397):
                    target = {1024:2.934502354934146,48397:2.7707708906976363}[i]
                    print("fresh vs original BPB delta",result["bpb"]-target,flush=True)
                    if abs(result["bpb"]-target)>.005:
                        raise ArithmeticError("fresh training drift above 0.005 BPB")
    copy_m = Nested(arm)
    copy_m.load_state_dict(torch.load(out/f"{arm}.pt",weights_only=True))
    equal(list(m.buffers()),list(copy_m.buffers()))
    if arm=="base":
        ref = torch.load(out.parent/"r59climb/srn.pt",weights_only=True)
        print("fresh vs original max scalar delta",max(float((v-ref[k]).abs().max())
              for k,v in m.state_dict().items()),flush=True)
    print("PASS reload",arm,digest(out/f"{arm}.pt"),flush=True)


@torch.no_grad()
def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    path = data/"r59climb/srn.pt"
    assert digest(path)=="12954aaac240b7fadc396db77e6ca87abd01853dbff14947d3fc637c43b5bd04"
    check(16,5)
    weights = torch.load(path,weights_only=True)
    for arm in ("base","shared","write"):
        preflight(weights,arm)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    assert cache.stat().st_size//4096==48397
    if out.name=="r68audit":
        audit(weights,val)
    else:
        for arm in ("base","shared","write"):
            fit(arm,cache,val,out)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
