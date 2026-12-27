"""R80 experimental runs: MLX, Metal first-order loss; CPU comparison."""
from pathlib import Path
import math
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_inside import ARMS, InsideAdam, paths, predict, loss
from nanochat.gpt import GPT, GPTConfig
from scripts.srn_r78 import shifted, prepare, digest, compare, make
from scripts.srn_climb import pair, check_causal


def verify(arm,seed):
    p = dict(InsideAdam(make(False),arm,seed).params)
    x,f,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(80)))
    p["out"] = mx.sin(mx.arange(1024).reshape(32,32))*.09
    p["other"] = -.8*p["out"]
    for d in (0,1,16):
        joint,z = paths(p,x,d)
        compare(joint.sum((-2,-1)),mx.ones(x.shape),2e-6,0)
        compare(predict(p,x,d).sum(-1),mx.ones(x.shape),2e-6,0)
        changed = mx.concatenate([x[:32],(x[32:]+1)%1015])
        compare(predict(p,x,d)[:32],predict(p,changed,d)[:32],2e-6,0)
        def oracle(w):
            mass,logits = paths(w,x,d)
            dist = sum(mass[...,i,j,None]*mx.softmax(logits[...,j,:],-1)
                       for i in range(2) for j in range(2))
            return -mx.log(mx.take_along_axis(dist,y[...,None],axis=-1)).mean()
        v,g = mx.value_and_grad(loss)(p,x,f,y,d)
        ref,r = mx.value_and_grad(oracle)(p)
        compare(v,ref,2e-5,0)
        for k in p:
            compare(g[k],r[k],3e-6,2e-3)
            if d==16:
                assert mx.abs(g[k]).max().item()>0,k
    print("PASS",arm,seed,"4-path replay, causal, normalized, all gradients",flush=True)


def batches(cache,n):
    with cache.open("rb") as stream:
        for _ in range(n):
            batch = torch.from_numpy(np.fromfile(stream,"<u2",2048).astype("int64")).view(32,64)
            assert batch.max()<1015
            yield batch


def run(out,cache,val,arm,seed,n):
    opt = InsideAdam(make(False),arm,seed)
    count = sum(v.size for v in opt.params.values())
    assert count<=123000
    @mx.compile
    def logloss(p,x,y):
        return -mx.log(mx.take_along_axis(predict(p,x),y[...,None],axis=-1)).sum()
    def score(p):
        total = 0.
        for batch in val.split(32):
            x,_,y = shifted(batch)
            total += logloss(p,x,y).item()
        return total/(math.log(2)*262007)
    initial = score(opt.params)
    assert abs(initial-3.9571462)<3e-6,initial
    print("start",arm,seed,count,initial,flush=True)
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    best = math.inf
    elapsed = 0.
    for i,batch in enumerate(batches(cache,n),1):
        start = time.monotonic()
        opt.step(shifted(batch),ds[i-1],i)
        elapsed += time.monotonic()-start
        if i==64:
            warm = elapsed
        if i in (1024,n) or i%8192==0:
            bpb = score(opt.params)
            assert math.isfinite(bpb)
            print(arm,seed,i,"BPB",bpb,"seconds",elapsed,"warm",2048*(i-64)/(elapsed-warm),flush=True)
            if bpb<best:
                best = bpb
                mx.savez(str(out/f"{arm}-{seed}-best.npz"),**opt.params)
    mx.savez(str(out/f"{arm}-{seed}-final.npz"),**opt.params)
    for tag,target in (("best",best),("final",bpb)):
        path = out/f"{arm}-{seed}-{tag}.npz"
        p = mx.load(str(path))
        assert p.keys()==opt.params.keys() and abs(score(p)-target)<1e-6
        x,f,y = shifted(val[:3])
        compare(logloss(p,x,y)/y.size,loss(p,x,f,y,16),3e-5,0)
        print("PASS replay",arm,seed,tag,digest(path),flush=True)


def paired_gpt(out,cache,val,seed):
    torch.manual_seed(seed)
    g = GPT(GPTConfig(sequence_len=64,vocab_size=1024,n_layer=2,n_embd=32,n_head=1,
                     n_kv_head=1,window_pattern="L"),pad_vocab_size_to=1)
    g.init_weights()
    assert sum(p.numel() for p in g.parameters())==122922
    x,y = pair(torch.arange(128).reshape(2,64),1015)
    check_causal(g,x)
    with torch.no_grad():
        ref = g(x).log_softmax(-1)
        torch.testing.assert_close(-ref.gather(-1,y[...,None]).mean(),g(x,y))
        old = g.lm_head.weight.clone()
        g.lm_head.weight.zero_()
        assert g(x).abs().max()==0 and ref.std()>0
        g.lm_head.weight.copy_(old)
    opt = torch.optim.AdamW(g.parameters(),lr=.004)
    g.train()
    for batch in batches(cache,1024):
        x,y = pair(batch,1015)
        assert torch.equal(x[:,1:],y[:,:-1]) and (x[:,0]==1015).all()
        opt.zero_grad(set_to_none=True)
        l = g(x,y)
        assert torch.isfinite(l)
        l.backward()
        opt.step()
    path = out/f"gpt-{seed}.pt"
    torch.save(g.state_dict(),path)
    saved = torch.load(path,weights_only=True)
    assert all(torch.equal(v,saved[k]) for k,v in g.state_dict().items())
    g.eval()
    with torch.no_grad():
        total = 0.
        for batch in val.split(16):
            x,y = pair(batch,1015)
            total -= g(x).log_softmax(-1).gather(-1,y[...,None]).double().sum().item()
    print("GPT",seed,1024,"BPB",total/(math.log(2)*262007),flush=True)


def main(data,out,selected=None):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    assert mx.default_device().type==mx.gpu
    screen = out.name=="r80screen"
    paired = out.name=="r80paired"
    arms = ARMS if screen else (selected,)
    seeds = (80,81,82) if paired else (75,)
    for seed in seeds:
        for arm in arms:
            assert arm in ARMS
            verify(arm,seed)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    for seed in seeds:
        if paired:
            paired_gpt(out,cache,val,seed)
        for arm in arms:
            run(out,cache,val,arm,seed,1024 if screen or paired else 48397)
    cache.unlink()


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
