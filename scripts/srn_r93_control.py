"""Matched R92 without learned rotations. Interval telemetry includes no validation."""
from pathlib import Path
import sys
import os
import subprocess
import time
import math
import mlx.core as mx
import torch
from scripts.srn_r92 import (Selective,verify,make,shifted,compare,loss,evaluate,
                             data_for,batches,schedule)
from scripts.srn_climb import digest


def no_turn(p,x,ds,y,depth):
    return loss(dict(p,turn=0.*p["turn"]),x,ds,y,depth)


def control():
    net = Selective(make(False))
    net.grad = mx.value_and_grad(no_turn)
    return net


def check():
    verify()
    net = control()
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(93)))
    ds = mx.full((4,3),4)
    p = dict(net.params,out=.06*mx.sin(mx.arange(1024).reshape(32,32)))
    l,g = net.grad(dict(p,turn=mx.ones((16,))),x,ds,y,4)
    base,b = mx.value_and_grad(loss)(p,x,ds,y,4)
    compare(l,base,2e-6,0)
    for k in g:
        compare(g[k],mx.zeros_like(g[k]) if k=="turn" else b[k],2e-6,2e-4)
    assert mx.abs(b["turn"]).max().item()>1e-9
    print("PASS R93 turn projection, full gradient parity on complementary weights",flush=True)


def telemetry():
    rss = int(subprocess.check_output(["ps","-o","rss=","-p",str(os.getpid())]))
    return [round(a/2**20,2) for a in (rss*1024,mx.get_active_memory(),mx.get_cache_memory(),mx.get_peak_memory())]


def train(data,out,factory=control,precheck=check,steps=48000):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    assert mx.default_device().type==mx.gpu
    precheck()
    mx.clear_cache()
    cache,val = data_for(data,out)
    net = factory()
    initial = evaluate(net.params,val,3,16)[0]
    assert abs(initial-3.9571462)<3e-6
    print("initial",initial,"params",sum(a.size for a in net.params.values()),flush=True)
    gen = torch.Generator().manual_seed(83)
    step = net.build(4)
    start = time.monotonic()
    elapsed,last = 0.,0
    pending = []
    for i,batch in enumerate(batches(cache,steps),1):
        x,_,y = shifted(batch)
        a = torch.rand((4,32),generator=gen)
        ds = mx.array((1+(a>.05).int()+(a>.2).int()+(a>.65).int()).numpy())
        l,net.params,net.m,net.v = step(net.params,net.m,net.v,x,ds,y,
            mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,net.params,net.m,net.v)
        pending.append(l)
        if len(pending)>1:
            assert math.isfinite(pending.pop(0).item())
        if i in (64,1024,steps) or i%4096==0:
            mx.eval(net.params,net.m,net.v)
            assert math.isfinite(pending.pop().item())
            delta = time.monotonic()-start
            elapsed += delta
            assert mx.abs(net.params["turn"]).max().item()==0.
            print(i,"interval tok/s",round((i-last)*2048/delta),"seconds",elapsed,
                  "MiB rss live cache peak",telemetry(),flush=True)
            if i in (1024,steps) or i%8192==0:
                path = out/"exits.npz"
                mx.savez(str(path),**net.params)
                p = mx.load(str(path))
                assert p.keys()==net.params.keys() and all(mx.array_equal(p[k],net.params[k]).item() for k in p)
                print(i,"BPB",evaluate(p,val,3,16)[0],"replay",digest(path),flush=True)
            last,start = i,time.monotonic()
    assert i==steps
    cache.unlink()


if __name__=="__main__":
    train(Path(sys.argv[1]),Path(sys.argv[2]))
