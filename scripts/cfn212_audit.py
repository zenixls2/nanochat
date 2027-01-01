"""Frozen R212 endpoint versus R131 and R104, with decoder spectra."""
from pathlib import Path
import sys
import torch
import numpy as np
import mlx.core as mx
from scripts import cfn212_full as full, cfn131, cfn107, cfn_r104 as wide
from scripts.cfn107_audit import load,evaluate,validation,graphs,restore,report


def main(data,pin):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    full.screen.check()
    wide.check()
    val,lengths=validation(data)
    assert val.numel()==103680 and lengths.sum()==262007
    fixture=graphs(restore(data/"r95full/bpe.json"))
    template,unpack=full.setup()
    p=load(data,"r212full",pin,template)
    z=unpack(p)
    for k in full.screen.KEYS:
        np.testing.assert_array_equal(np.asarray(z[k]),np.hstack([np.asarray(p[k]),np.asarray(p["extra_"+k])]))
    x=wide.shifted(val[:8])[0]
    ref=cfn107.oracle(z,np.asarray(x.T),"dense131")
    actual=np.asarray(wide.predict(z,x))
    tv=.5*np.abs(actual-ref).sum(-1).max()
    assert tv<1e-4
    print("FP64 max TV",tv,"flips",(actual.argmax(-1)!=ref.argmax(-1)).sum())
    bits={}
    for name,w in [
        ("r212full",z),
        ("r131",load(data,"r131","14d0f25b0a6d6a14ea439346559418d143047177ed96a2b5c0f0c575a0ace3b4",cfn131.initial())),
        ("r104full",load(data,"r104full","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8",wide.initial()))]:
        e=np.asarray(w.get("decoder",w["E"]),float)
        for key in ("decoder","out","other"):
            a=e if key=="decoder" else e@np.asarray(w[key],float).T
            s=np.linalg.svd(a-a.mean(0),compute_uv=False)
            print(name,key,"centered rank",(s>s[0]*1e-5).sum(),"participation",(s@s)**2/(s**4).sum())
        bits[name]=evaluate(name,lambda x:wide.predict(w,x),val,fixture)
    for name in ("r131","r104full"):
        print("r212full minus",name)
        report(bits["r212full"]-bits[name],lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
