"""Paired comparisons of fixed language-only endpoints."""
from pathlib import Path
import sys
import torch
import numpy as np
import mlx.core as mx
from scripts import cfn107 as cfn, cfn_r104 as wide
from scripts.cfn107_audit import load
from scripts.srn_r102_audit import evaluate, validation, graphs, restore, outcomes, report


def main(data, pin, control=None):
    if control in (None,"r129","r130"):
        candidates = [(control or "r127",pin)]
    else:
        candidates = [("r125",pin),("r126",control)]
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    wide.check()
    for name in ["r115"]+[a for a,_ in candidates]:
        cfn.check(*cfn.config(name))
    vocab, choice = outcomes(np.array([[.1,.6,.3],[.4,.4,.2],[.6,.1,.3]]),
                             np.array([[0,1],[1,2],[1,2]]), np.array([1,0,1]))
    assert vocab.tolist() == [True,False,False] and choice.all()
    val, lengths = validation(data)
    assert val.numel() == 103680 and lengths.sum() == 262007
    fixture = graphs(restore(data/"r95full/bpe.json"))
    x = wide.shifted(val[:8])[0]
    bits = {}
    for name, pin in [
        ("r104full","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8"),
        ("r115","a9d61e3e55c53bc4dcc1fc029829c27cfc49ae18948d73ae3bde1b230ec311dc"),
        *candidates,
    ]:
        if name == "r104full":
            z = load(data,name,pin,wide.initial())
        else:
            mode = cfn.config(name)[0]
            p = load(data,name,pin,cfn.initial(mode))
            assert sum(a.size for a in p.values()) == 122144
            cfn.precision(p,x,mode)
            z = cfn.expand(p,mode)
        if len(candidates)==1:
            sv = np.linalg.svd(np.asarray(z["E"],dtype=float),compute_uv=False)
            print(name,"rank @1e-5",sum(sv>sv[0]*1e-5),"participation",
                  (sv**2).sum()**2/(sv**4).sum())
        bits[name] = evaluate(name,lambda a: wide.predict(z,a),val,fixture)
        assert abs(bits[name].sum()/262007-wide.score(z,val,3,16)[0]) < 2e-6
    assert abs(bits["r104full"].sum()/262007-1.9014043816100332) < 2e-6
    assert abs(bits["r115"].sum()/262007-2.0957686724277123) < 2e-6
    target = candidates[0][0]
    for other in bits:
        if other != target:
            print(target,"minus",other)
            report(bits[target]-bits[other],lengths)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
