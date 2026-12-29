"""Matched R92 without learned rotations. Interval telemetry includes no validation."""
from pathlib import Path
import sys
import os
import subprocess
import time
import math
import hashlib
import numpy as np
import tempfile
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


def blocks(cache,first,end,gen):
    """Only training IDs, one bounded read per 128 updates; do not map the shard."""
    with cache.open("rb") as f:
        f.seek(first*4096)
        for start in range(first,end,128):
            n = min(128,end-start)
            ids = np.frombuffer(f.read(n*4096),"<u2").reshape(n,32,64)
            assert ids.max()<1015
            y = np.ascontiguousarray(ids.transpose(0,2,1),dtype=np.int32)
            x = np.empty_like(y)
            x[:,0],x[:,1:] = 1015,y[:,:-1]
            a = torch.rand((n,4,32),generator=gen).numpy()
            ds = 1+(a>.05).astype(np.int32)+(a>.2)+(a>.65)
            for j in range(n):
                yield mx.array(x[j]),mx.array(ds[j]),mx.array(y[j])


def fingerprint(net,gen):
    h = hashlib.sha256(gen.get_state().numpy().tobytes())
    for name in ("params","m","v"):
        for k,v in sorted(getattr(net,name).items()):
            h.update(f"{name}/{k}/{v.shape}".encode())
            h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def save_state(path,net,gen,i,elapsed):
    state = {name+"/"+k:np.asarray(v) for name in ("params","m","v")
             for k,v in getattr(net,name).items()}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**state,rng=gen.get_state().numpy(),step=i,elapsed=elapsed)
    os.replace(tmp,path)
    return digest(path)


def restore(path,sha,net,gen):
    assert digest(path)==sha
    with np.load(path,allow_pickle=False) as state:
        for name in ("params","m","v"):
            tree = getattr(net,name)
            for k,v in tree.items():
                a = state[name+"/"+k]
                assert a.shape==v.shape and a.dtype==np.float32 and np.isfinite(a).all()
                tree[k] = mx.array(a)
        gen.set_state(torch.from_numpy(state["rng"]))
        return int(state["step"]),float(state["elapsed"])


def check_stream(factory):
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d)/"test.u16"
        (np.arange(131*2048)%1015).astype("<u2").tofile(cache)
        gen = torch.Generator().manual_seed(83)
        ref = torch.Generator().manual_seed(83)
        net = factory()
        for idx,(batch,(x,ds,y)) in enumerate(zip(batches(cache,131),blocks(cache,0,131,gen),strict=True)):
            xx,_,yy = shifted(batch)
            a = torch.rand((4,32),generator=ref)
            assert mx.array_equal(x,xx).item() and mx.array_equal(y,yy).item()
            assert np.array_equal(np.asarray(ds),(1+(a>.05).int()+(a>.2).int()+(a>.65).int()).numpy())
            if idx==0:
                _,net.params,net.m,net.v = net.build(4)(net.params,net.m,net.v,x,ds,y,
                    mx.array(schedule(1)),mx.array(.1),mx.array(.001))
                mx.eval(net.params,net.m,net.v)
            if idx==127:
                path = Path(d)/"state.npz"
                other = factory()
                resumed = torch.Generator()
                assert restore(path,save_state(path,net,gen,128,1.),other,resumed)==(128,1.)
                for name in ("params","m","v"):
                    for k,v in getattr(net,name).items():
                        assert mx.array_equal(v,getattr(other,name)[k]).item()
                replay = blocks(cache,128,131,resumed)
            elif idx>127:
                assert all(mx.array_equal(u,v).item() for u,v in zip(next(replay),(x,ds,y)))
        assert torch.equal(gen.get_state(),ref.get_state())
    print("PASS R93 stream, Adam state, next input and depth RNG replay",flush=True)


def train(data,out,factory=control,precheck=check,steps=48000,score=evaluate,prepare_data=data_for):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    assert mx.default_device().type==mx.gpu
    gen = torch.Generator().manual_seed(83)
    resume = out/"rolling.npz"
    valid = out/"heldout.npy"
    marker = os.environ.pop("R93_SEGMENT_FD",None)
    if marker is not None:
        with os.fdopen(int(marker),"r") as pipe:
            pid,run,sha,vsha,expected = pipe.read(512).split(":")
        assert pid==str(os.getpid()) and run==out.name
        cache = out/"train.u16"
        assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
        assert digest(valid)==vsha
        val = torch.from_numpy(np.load(valid,allow_pickle=False))
        net = factory()
        first,elapsed = restore(resume,sha,net,gen)
        assert fingerprint(net,gen)==expected
        assert 0<first<steps and first%128==0
        print("restored",first,"RSS",telemetry(),"state SHA",expected,flush=True)
    else:
        precheck()
        check_stream(factory)
        mx.clear_cache()
        cache,val = prepare_data(data,out)
        np.save(valid,val.numpy())
        vsha = digest(valid)
        net = factory()
        initial = score(net.params,val,3,16)[0]
        assert abs(initial-3.9571462)<3e-6
        print("initial",initial,"params",sum(a.size for a in net.params.values()),flush=True)
        first,elapsed = 0,0.
    step = net.build(4)
    start = time.monotonic()
    last = first
    pending = []
    for i,(x,ds,y) in enumerate(blocks(cache,first,steps,gen),first+1):
        l,net.params,net.m,net.v = step(net.params,net.m,net.v,x,ds,y,
            mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,net.params,net.m,net.v)
        pending.append(l)
        if len(pending)>1:
            assert math.isfinite(pending.pop(0).item())
        if i in (64,1024,steps) or i%1024==0 or (out.name=="r93rss" and i==512):
            mx.eval(net.params,net.m,net.v)
            assert math.isfinite(pending.pop().item())
            delta = time.monotonic()-start
            elapsed += delta
            if score is evaluate:
                assert mx.abs(net.params["turn"]).max().item()==0.
            else:
                assert "turn" not in net.params
            mem = telemetry()
            print(i,"interval tok/s",round((i-last)*2048/delta),"seconds",elapsed,
                  "MiB rss live cache peak",mem,flush=True)
            if i in (1024,steps) or i%8192==0:
                path = out/"exits.npz"
                mx.savez(str(path),**net.params)
                p = mx.load(str(path))
                assert p.keys()==net.params.keys() and all(mx.array_equal(p[k],net.params[k]).item() for k in p)
                print(i,"BPB",score(p,val,3,16)[0],"replay",digest(path),flush=True)
                del p
            # Replace this process, not the watchdog or its child PID. At a
            # block boundary no sampled depths or queued gradients are lost.
            if i<steps and i%128==0 and (i-first>=8192 or mem[0]>=950 or out.name=="r93rss" and i==512):
                assert i%128==0
                sha = save_state(resume,net,gen,i,elapsed)
                print("segment",i,sha,flush=True)
                rd,wr = os.pipe()
                with os.fdopen(wr,"w") as pipe:
                    pipe.write(f"{os.getpid()}:{out.name}:{sha}:{vsha}:{fingerprint(net,gen)}")
                os.set_inheritable(rd,True)
                os.environ["R93_SEGMENT_FD"] = str(rd)
                if "R93_LAUNCHER" in os.environ:
                    os.chdir(data)
                    os.execv(sys.executable,[sys.executable,os.environ["R93_LAUNCHER"],out.name])
                os.execv(sys.executable,[sys.executable,"-m",sys.modules["__main__"].__spec__.name,
                                         *sys.argv[1:]])
            last,start = i,time.monotonic()
    assert i==steps
    cache.unlink()
    valid.unlink()
    resume.unlink(missing_ok=True)


if __name__=="__main__":
    out = Path(sys.argv[2])
    train(Path(sys.argv[1]),out,steps=1024 if out.name=="r93rss" else 48000)
