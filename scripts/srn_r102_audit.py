"""Frozen R102 and controls. Inputs only; labels used outside prediction."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import mlx.core as mx
from scripts import srn_r102 as field, srn_r98 as compat, srn_r96 as lt
from scripts.srn_r93_control import control, digest, shifted, compare
from scripts.srn_r97_audit import validation,report,graphs,restore,outcomes
from nanochat.srn_fusion import predict
from nanochat.srn_field import chunk


def evaluate(arm,read,val,fixture):
    get = mx.compile(read)
    x,_,_ = shifted(val[:3])
    pr = get(x)
    compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
    compare(pr,read(x),7e-5,6e-4)
    for cut in (3,16,31,49):
        compare(pr[:,:cut],get(mx.concatenate([x[:cut],(x[cut:]+1)%1015]))[:,:cut],6e-6,0)
    ids,t,opts,gold = fixture
    rows = []
    for j in range(0,len(ids),32):
        b = mx.array(ids[j:j+32].T)
        ix = mx.array(t[j:j+32].astype(np.int32))
        row = get(b)[mx.arange(32),ix]
        if not j:
            alt = mx.where(mx.arange(64)[:,None]>ix[None,:],313,b)
            compare(row,get(alt)[mx.arange(32),ix],6e-6,0)
        rows.append(np.asarray(row))
    for tag,hit in zip(("vocab","choice"),outcomes(np.concatenate(rows),opts,gold)):
        print(arm,tag,hit.sum(),"strict",hit.reshape(-1,4).all(1).sum(),flush=True)
    bits = []
    for batch in val.split(32):
        x,_,y = shifted(batch)
        bits.append(np.asarray(-mx.log2(mx.take_along_axis(get(x),y.T[...,None],-1)[...,0])))
    result = np.concatenate(bits).astype(float)
    assert np.isfinite(result).all()
    print(arm,"BPB",result.sum()/262007,flush=True)
    return result


def scaling(p,val):
    # Synthetic length stress only. Compare chunk streaming to the same
    # model's explicit source representation. Never assign long-context BPB.
    def step(ids,state):
        return chunk(p,ids,state)
    run = mx.compile(step)
    seq = val[:64].numpy().reshape(-1,16)
    ids = [mx.array(v[None].astype("i")) for v in seq]
    _,state = chunk(p,ids[0])
    mx.eval(run(ids[1],state))
    for size in (64,256,1024,4096):
        times = []
        for _ in range(5):
            start = time.monotonic()
            h,state = chunk(p,ids[0])
            for v in ids[1:size//16]:
                h,state = run(v,state)
            mx.eval(h,state)
            times.append(time.monotonic()-start)
        assert sum(t.nbytes for t in state)==1296 and mx.isfinite(h).all().item()
        print("stream",size,"us/token",1e6*np.median(times)/size,flush=True)


def main(data,sha):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(4)
    field.check()
    compat.check()
    lt.check("lt")
    assert outcomes(np.eye(10)[[7]],np.array([[5,7]]),np.array([1]))[0].item()
    val,lengths = validation(data)
    fixture = graphs(restore(data/"r95full/bpe.json"))
    def load(name,pin,net):
        path = data/name/"exits.npz"
        assert digest(path)==pin
        p = mx.load(str(path))
        assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in net.params.items()}
        return p
    p = load("r102full",sha,field.model())
    r93 = load("r93bounded","526665f29ec7c24f8cd831a82341ee6d24691b5972050e8967af467c225b0684",control())
    r98 = load("r98full","5a89df29bcc24e315e1ab8b626fa8e0e2ad89c8127d11f0388237779efe2c5f6",compat.model())
    r96 = load("r96lt","8f057e8fb6b50e875efeb69b67917594ff3c48429351bea22ac9d89d11686d4d",lt.model("lt"))
    compare(field.probabilities(p,shifted(val[:3])[0]),
            field.probabilities(p,shifted(val[:3])[0],"dense"),5e-5,5e-4)
    ref = evaluate("R102",lambda x:field.probabilities(p,x),val,fixture)
    for name,f,expected in [
        ("R98",lambda x:compat.probabilities(r98,x),2.136146),
        ("R93",lambda x:predict(r93,x),2.107484),
        ("LT",lambda x:lt.probabilities(r96,x,"lt",4),2.101276)]:
        bits = evaluate(name,f,val,fixture)
        assert abs(bits.sum()/262007-expected)<3e-6
        print("R102 minus",name)
        report(ref-bits,lengths)
        mx.clear_cache()
    for mode in ("flat","reset","nolocal","straight"):
        bits = evaluate(mode,lambda x:field.probabilities(p,x,mode),val,fixture)
        if mode=="reset":
            assert np.max(np.abs(bits[:,:16]-ref[:,:16]))<.003
        print(mode,"minus R102")
        report(bits-ref,lengths)
        mx.clear_cache()
    scaling(p,val)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
