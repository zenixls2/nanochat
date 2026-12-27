"""Train shared exits with target-independent cache depths."""
from pathlib import Path
import sys
import math
import time
import torch
import mlx.core as mx
from nanochat.srn_exits import ExitAdam, WEIGHTS, layers, project, commit, logprob
from nanochat.srn_lastkv import head
from nanochat.srn_backprop import schedule
from scripts.srn_r81 import verify, score, prepare, digest, compare, make, shifted, batches


def replay(p,x,ds):
    state = None
    for c,t in enumerate(range(0,len(x),16)):
        ids = x[t:t+16]
        for h,diff,slots,tail in layers(p,ids,state,4):
            yield t,project(p,ids,h,diff)
        state = commit(state,slots,tail,ds[c])


def check():
    verify()
    opt = ExitAdam(make(False))
    p = dict(opt.params)
    p["out"] = .06*mx.sin(mx.arange(1024).reshape(32,32))
    p["other"] = -.7*p["out"]
    x,_,y = shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(83)))
    for d in range(1,5):
        r,z = head(p,x,d)
        for t,(a,b) in list(replay(p,x,mx.full((4,2),d)))[d-1::4]:
            compare(a,r[t:t+16].transpose(1,0,2),3e-6,0)
            compare(b,z[t:t+16].transpose(1,0,2,3),1e-5,1e-5)
    ds = mx.array([[1,4],[3,2],[4,1],[2,3]])
    def oracle(w):
        return -sum(WEIGHTS[j%4]*logprob(r,z,y[t:t+16]).sum()
                    for j,(t,(r,z)) in enumerate(replay(w,x,ds)))/y.size
    l,g = opt.grad(p,x,ds,y,4)
    o,r = mx.value_and_grad(oracle)(p)
    compare(l,o,1e-5,0)
    for k in p:
        compare(g[k],r[k],3e-6,2e-3)
    changed = mx.concatenate([x[:35],(x[35:]+1)%1015])
    for (t,(a,b)),(_, (u,v)) in zip(replay(p,x,ds),replay(p,changed,ds)):
        if t<=34:
            compare(a[:,:35-t],u[:,:35-t],1e-6,0)
            compare(b[:,:35-t],v[:,:35-t],1e-6,0)
    print("PASS R83 fixed depth 1-4, mixed history, Metal NLL and all gradients, suffix",flush=True)


def data_for(data,out):
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    return cache,val


def main(data,out,*,optimizer=ExitAdam,verify_model=check,evaluate=score,conditions=(1,2,3,4,5)):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    assert mx.default_device().type==mx.gpu
    verify_model()
    mx.clear_cache()
    cache,val = data_for(data,out)
    opt = optimizer(make(False))
    initial = evaluate(opt.params,val,3,16)[0]
    assert abs(initial-3.9571462)<3e-6
    print("start",initial,flush=True)
    gen = torch.Generator().manual_seed(83)
    step = opt.build(4)
    start = time.monotonic()
    excluded = 0.
    pending = []
    for i,batch in enumerate(batches(cache,48000),1):
        x,_,y = shifted(batch)
        a = torch.rand((4,32),generator=gen)
        ds = mx.array((1+(a>.05).int()+(a>.2).int()+(a>.65).int()).numpy())
        l,opt.params,opt.m,opt.v = step(opt.params,opt.m,opt.v,x,ds,y,
            mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,opt.params,opt.m,opt.v)
        pending.append(l)
        if len(pending)>1:
            assert math.isfinite(pending.pop(0).item())
        if i in (64,1024,48000) or i%8192==0:
            mx.eval(opt.params,opt.m,opt.v)
            assert math.isfinite(pending.pop().item())
            mark = time.monotonic()
            if i==64:
                warm = mark
                continue
            path = out/"exits.npz"
            mx.savez(str(path),**opt.params)
            p = mx.load(str(path))
            assert p.keys()==opt.params.keys() and all(mx.array_equal(p[k],opt.params[k]).item() for k in p)
            vals = [evaluate(p,val,d,16)[0] for d in conditions]
            print(i,"BPB",vals,"seconds",mark-start-excluded,"warm",
                  (i-64)*2048/(mark-warm-excluded),"replay",digest(path),flush=True)
            excluded += time.monotonic()-mark
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
