"""R98: frozen paired scores, information retained and development probes."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts.srn_r98 import model,check,baseline,probabilities,compare,shifted
from scripts.srn_r97 import check as check97,digest
from scripts.srn_r97_audit import outcomes,graphs,restore,validation,report
from nanochat.srn_compat import independent


def score(p,mode,val,fixture):
    if mode=="neutral":
        p = dict(p,compat=mx.zeros_like(p["compat"]))
    def read(x):
        if mode=="plain":
            return baseline(p,x,"plain")
        return probabilities(p,x,"metal" if mode=="neutral" else mode)
    get = mx.compile(read)
    x,_,_ = shifted(val[:3])
    pr = get(x)
    compare(pr.sum(-1),mx.ones_like(pr[...,0]),5e-6,0)
    compare(pr,read(x),4e-5,3e-4)
    if mode=="neutral":
        compare(pr,baseline(p,x,"plain"),6e-5,5e-4)
    for cut in (3,16,34,51):
        alt = mx.concatenate([x[:cut],(x[cut:]+1)%1015])
        compare(pr[:,:cut],get(alt)[:,:cut],5e-6,0)
    bits = []
    for batch in val.split(32):
        x,_,y = shifted(batch)
        bits.append(np.asarray(-mx.log2(mx.take_along_axis(get(x),y.T[...,None],-1)[...,0])))
    bits = np.concatenate(bits).astype(float)
    assert np.isfinite(bits).all()
    ids,t,opts,gold = fixture
    rows = []
    for j in range(0,len(ids),32):
        b = mx.array(ids[j:j+32].T)
        ix = mx.array(t[j:j+32].astype(np.int32))
        pred = get(b)[mx.arange(32),ix]
        if j==0:
            alt = mx.where(mx.arange(64)[:,None]>ix[None,:],313,b)
            compare(pred,get(alt)[mx.arange(32),ix],5e-6,0)
        rows.append(np.asarray(pred))
    print(mode,"BPB",bits.sum()/262007,flush=True)
    for tag,hit in zip(("vocab","choice"),outcomes(np.concatenate(rows),opts,gold)):
        print(tag,hit.sum(),"strict",hit.reshape(-1,4).all(1).sum(),flush=True)
    return bits


def coupling(p,val):
    trace = []
    x,_,_ = shifted(val[:32])
    probabilities(p,x,"metal",trace)
    def mi(b):
        return (b*(mx.log2(mx.maximum(b,1e-30))-mx.log2(mx.maximum(independent(b),1e-30)))).sum(-1).mean()
    print("mean within-token MI bits, first 32 sequences, by round",
          np.asarray(mx.stack([mi(b) for b,_,_ in trace])).reshape(4,5).mean(0))


def main(data,sha):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    v,c = outcomes(np.eye(10)[[7,1]],np.array([[5,7],[5,7]]),np.array([1,1]))
    assert v.tolist()==c.tolist()==[True,False]
    check()
    check97("plain")
    val,lengths = validation(data)
    fixture = graphs(restore(data/"r95full/bpe.json"))
    path = data/"r98full/exits.npz"
    control = data/"r97plain/exits.npz"
    assert digest(path)==sha
    assert digest(control)=="003bb39e83a9ddea0773a834372c62f9173e2abba7bad99332e54ac8a7669aa8"
    p = mx.load(str(path))
    template = model().params
    assert p.keys()==template.keys() and all(p[k].shape==v.shape for k,v in template.items())
    coupling(p,val)
    for mode in ("metal","plain","neutral","product","uniform"):
        bits = score(mx.load(str(control)) if mode=="plain" else p,mode,val,fixture)
        if mode=="metal":
            ref = bits
        else:
            if mode=="plain":
                assert abs(bits.sum()/262007-2.12223507)<2e-6
            if mode=="uniform":
                assert np.max(np.abs(bits[:,:16]-ref[:,:16]))<.003
            report(bits-ref,lengths)
        mx.clear_cache()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
