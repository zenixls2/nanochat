"""R67 fresh paired runs. Frozen split, one worker, no validation selection."""
import sys
import json
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_shared import Shared
from nanochat.srn_future import Future
from scripts.srn_climb import prepare,digest
from scripts.srn_precision_train import evaluate


def check(c,mode):
    net = Shared(c,mode)
    y = np.array([[37,16]],dtype=np.int32)
    x = np.array([[1015,37]],dtype=np.int32)
    probs = np.array(net.predict(x))
    t = np.array(net.a[0]).astype(float)
    np.testing.assert_allclose(t.sum(1),1,atol=2e-6)
    if mode!="dense":
        group = np.eye(c).repeat(net.p**2,0)
        projection = group@np.array(net.kern)
        if mode=="write":
            projection = .75*projection+.25*np.tile(np.array(net.write).reshape(-1,c),(c,1))
        np.testing.assert_allclose(t@group,projection,atol=1e-6)
    # Enumerate all 65536 latent edges for a two-observation sequence.
    u = np.asarray(net.b[0]).astype(float)
    e = u/u.sum(-1,keepdims=True)  # initial gates all ones
    weight = (np.array(net.pi[0])*e[:,37])[:,None]*t*e[:,16]
    stats = net.expected(y)
    np.testing.assert_allclose(np.array(stats[1][0]),weight/weight.sum(),atol=1e-8)
    np.testing.assert_allclose(stats[-1].item(),np.log(weight.sum()),atol=2e-5)
    net.maximize(stats,eta=.1)
    assert np.abs(np.array(net.predict(x))-probs).max()>1e-7
    if mode in ("shared","tied","split","write"):
        counts = (weight/weight.sum()).reshape(c,net.p,net.p,c,net.p,net.p)
        a = np.einsum("cuvdij->dui",counts)
        b = np.einsum("cuvdij->dvj",counts)
        ab = np.stack([a+b] if mode=="tied" else [a,b])+.001
        old = Shared(c,mode)
        if mode=="write":
            j = .25*np.array(old.write)[None]
            k = .75*np.array(old.kern)[:,None,None,:]
            mass = counts.sum((4,5))*j/(j+k)
            target = mass.sum(0)+.001
            np.testing.assert_allclose(np.array(net.write),.9*np.array(old.write)+
                                       .1*target/target.sum(-1,keepdims=True),atol=2e-6)
            np.testing.assert_allclose(np.array(net.route).sum(1),1,atol=1e-6)
        np.testing.assert_allclose(np.array(net.private),.9*np.array(old.private)+
                                   .1*ab/ab.sum(-1,keepdims=True),atol=2e-6)
    shifted = np.array([[1015,37,16,8]],dtype=np.int32)
    pred = np.array(net.predict(shifted))
    shifted[:,2:] = 29
    np.testing.assert_allclose(np.array(net.predict(shifted))[:,:2],pred[:,:2],atol=2e-7)
    future = Future(net)
    np.testing.assert_allclose(np.array(future.fork().observe(37).next()),pred[0,1],atol=1e-6)
    # Sum all first-token/site paths in FP64, including the learned gates.
    gates = np.array(net.g).astype(float)
    d = np.prod([gates[r] for r in net.addresses(np.arange(1024))],axis=0)
    u = np.array(net.b[0]).astype(float)
    z = d@u.T
    w = u.T*d[1015,:,None]*(np.array(net.pi[0])/z[1015])
    ref = ((w@np.array(net.a[0])/z)@u*d).sum(0)
    np.testing.assert_allclose(np.array(future.skip().next()),ref,atol=2e-7)
    print("PASS weighted edge, intervention, causal and full future",c,mode,flush=True)


def diagnostics(net):
    t = np.array(net.a[0]).astype(float)
    t /= t.sum(-1,keepdims=True)
    u,d,*_ = net.tables(np.array([[net.bos]],dtype=np.int32))
    e = np.array(u*d).astype(float)
    e /= e.sum(-1,keepdims=True)
    # Swap the two private pairings at each c, with identical marginals.
    p,c = net.p,net.c
    eye = np.eye(256).reshape(c,p,p,256)
    delta = (eye[:,0,0]+eye[:,1,1]-eye[:,1,0]-eye[:,0,1])/2
    common = (eye-np.roll(eye,1,0)).mean((1,2))
    result = {}
    for depth in (0,1,8,16):
        power = np.linalg.matrix_power(t,depth)
        tv = lambda a: float(np.abs(a).sum(-1).mean()/2)
        result[depth] = dict(private=tv(delta@power),relation=tv(common@power),
                             into_c=tv((delta@power).reshape(c,c,-1).sum(2)),
                             token=tv(delta@power@e),relation_token=tv(common@power@e))
    return result


def run(cache,val,out,c,mode,steps):
    net = Shared(c,mode)
    fields = net.fields
    size = sum(getattr(net,k).size for k in fields)
    path = out/f"{mode}{c}.npz"
    start = time.monotonic()
    with cache.open("rb") as f:
        for i in range(1,steps+1):
            y = np.fromfile(f,dtype="<u2",count=2048).astype(np.int32).reshape(32,64)
            assert y.max()<net.bos
            net.maximize(net.expected(y),.1*(1+(i-1)/128)**(-.55))
            if i in (1024,steps) or i%8192==0:
                score = evaluate(net,val)
                entry = dict(mode=mode,c=c,params=size,step=i,bpb=score,
                             seconds=time.monotonic()-start,peak_mib=mx.get_peak_memory()/2**20)
                print(entry,flush=True)
                if i==steps:
                    entry["contrasts"] = diagnostics(net)
                with (out/"curve.jsonl").open("a") as log:
                    print(json.dumps(entry),file=log)
                tmp = out/"writing.npz"
                np.savez(tmp,step=i,**{k:np.array(getattr(net,k)) for k in fields})
                tmp.replace(path)
    copy = Shared(c,mode,seed=77)
    with np.load(path,allow_pickle=False) as ck:
        assert set(ck.files)==set(fields)|{"step"} and int(ck["step"])==steps
        for k in fields:
            setattr(copy,k,mx.array(ck[k]))
    copy.compile_tables()
    np.testing.assert_allclose(evaluate(copy,val),score,atol=1e-6)
    print("PASS final held-out replay",path,digest(path),flush=True)


def main(data,out):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    screen = out.name=="r67screen"
    jobs = [(16,"shared"),(16,"independent"),(16,"write")]
    if screen:
        jobs += [(16,"dense"),(4,"shared"),(64,"shared"),(16,"split"),(16,"tied")]
    for c,mode in jobs:
        check(c,mode)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    assert cache.stat().st_size//4096==48397
    for c,mode in jobs:
        run(cache,val.numpy().astype(np.int32),out,c,mode,1024 if screen else 48397)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
