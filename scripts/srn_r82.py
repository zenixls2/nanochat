"""R82: controlled MLX speed and depth experiments."""
from pathlib import Path
import sys
import time
import math
import torch
import mlx.core as mx
from nanochat import srn_lastkv_fast as fast
from nanochat import srn_lastkv as ref
from nanochat.srn_backprop import adam_update
from scripts.srn_r81 import verify, score, prepare, digest, compare, make, shifted, batches


def check():
    verify()
    x,f,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(82)))
    for damped in (False,True):
        opt = fast.FastLoop(make(False),damped)
        p = dict(opt.params)
        p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
        p["other"] = -.7*p["out"]
        for d in (1,2,3,4):
            r,z = fast.head(p,x,d)
            a,b = ref.head(p,x,d,16)
            compare(r,a,3e-6,0)
            compare(z,b,1e-5,1e-5)
            changed = mx.concatenate([x[:35],(x[35:]+7)%1015])
            rr,zz = fast.head(p,changed,d)
            compare(zz[:35],z[:35],1e-6,0)
            compare(rr[:35],r[:35],1e-6,0)
            l,g = opt.grad(p,x,f,y,d)
            o,t = mx.value_and_grad(ref.loss)(p,x,y,d,16)
            compare(l,o,3e-6,0)
            for key in p:
                compare(g[key],t[key],3e-6,1e-3)
            if d==4:
                if damped:
                    assert mx.abs(g["step"]).max().item()>0
                new = adam_update(p,opt.m,opt.v,g,1e-5,.1,.001)[0]
                old = adam_update(p,opt.m,opt.v,t,1e-5,.1,.001)[0]
                for k in p:
                    compare(new[k],old[k],3e-6,1e-4)
    print("PASS optimized logits, routes, all gradients, Adam and causal masks at depths 1-4",flush=True)
    mx.clear_cache()


def train(out,cache,val,arm,n):
    opt = ref.LoopAdam(make(False),3,16) if arm=="ref" else fast.FastLoop(make(False),arm=="damped")
    initial = score(opt.params,val,3,16)[0]
    assert abs(initial-3.9571462)<3e-6
    # E[D]=2.9375. Draw once per minibatch, independent of its contents.
    rng = torch.Generator().manual_seed(82)
    depths = torch.tensor([1,2,2]+[3]*10+[4]*3)[torch.randint(16,(n,),generator=rng)].tolist()
    if arm=="late":
        # Protect the early trajectory, then smoothly introduce fourth-round credit.
        # The weaker depths retain a small share. Never use validation to choose depth.
        thresholds = torch.clamp((torch.arange(n)-24576)/8192,0,1)
        draw = torch.rand(n,generator=rng)
        depths = (3+(draw<.40*thresholds).long()
                  -(draw>1-.06*thresholds).long()-(draw>1-.01*thresholds).long()).tolist()
        print("depth counts",[depths.count(j) for j in range(1,5)],flush=True)
    print("start",arm,initial,flush=True)
    start = time.monotonic()
    pending = []
    skipped = 0.
    for i,batch in enumerate(batches(cache,n),1):
        d = depths[i-1] if arm in ("mix","damped","late") else 3
        inputs = shifted(batch)
        if arm=="ref":
            opt.step(inputs,2,i)
        else:
            # Keep one update in flight; no stale parameters or gradient accumulation.
            from nanochat.srn_backprop import schedule
            if d not in opt.graphs:
                opt.graphs[d] = opt.build(d)
            l,opt.params,opt.m,opt.v = opt.graphs[d](opt.params,opt.m,opt.v,*inputs,
                mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            mx.async_eval(l,opt.params,opt.m,opt.v)
            pending.append(l)
            if len(pending)>1:
                assert math.isfinite(pending.pop(0).item())
        if i==64 or i==n or i%8192==0:
            mx.eval(opt.params,opt.m,opt.v)
            assert all(math.isfinite(v.item()) for v in pending)
            pending.clear()
            if i==64:
                warm = time.monotonic()
            elif i!=n:
                mark = time.monotonic()
                print(arm,i,[score(opt.params,val,j,16)[0] for j in (3,4)],mark-start-skipped,flush=True)
                mx.savez(str(out/"latest.npz"),**opt.params)
                skipped += time.monotonic()-mark
    end = time.monotonic()
    path = out/f"{arm}.npz"
    mx.savez(str(path),**opt.params)
    p = mx.load(str(path))
    assert p.keys()==opt.params.keys() and all(mx.array_equal(p[k],opt.params[k]).item() for k in p)
    metrics = [score(p,val,d,16)[0] for d in (1,2,3,4,5)]
    print(arm,n,"seconds",end-start-skipped,"warm",(n-64)*2048/(end-warm-skipped),
          "BPB",metrics,"step",mx.sigmoid(p["step"]).item() if "step" in p else 1.,
          "replay",digest(path),flush=True)
    mx.clear_cache()


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    assert mx.default_device().type==mx.gpu
    check()
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    if out.name=="r82screen":
        for arm in ("ref","fast","mix","damped"):
            train(out,cache,val,arm,1024)
    else:
        assert out.name in ("r82mix","r82damped","r82late")
        train(out,cache,val,out.name[3:],48397)
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
