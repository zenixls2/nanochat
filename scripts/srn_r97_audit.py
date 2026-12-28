"""Frozen R97 interventions and R87 development graphs; no fitting."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts.srn_r97 import model, check, probabilities, shifted, digest, compare
from scripts.srn_r96_paired import validation, report, measure, check as check_lt
from scripts.srn_r87 import graphs, restore


def unique(p,gold):
    return (p.argmax(1)==gold)&((p==p.max(1,keepdims=True)).sum(1)==1)


def outcomes(p,opts,gold):
    token = opts[np.arange(len(gold)),gold]
    return unique(p,token),unique(np.take_along_axis(p,opts,axis=1),gold)


def audit(p,arm,val,fixture):
    x,_,_ = shifted(val[:3])
    pr = probabilities(p,x,arm)
    compare(pr.sum(-1),mx.ones((3,64)),4e-6,0)
    for cut in (16,31,50):
        alt = mx.concatenate([x[:cut],(x[cut:]+1)%1015])
        compare(pr[:,:cut],probabilities(p,alt,arm)[:,:cut],4e-6,0)
    get = mx.compile(lambda a: probabilities(p,a,arm))
    compare(pr,get(x),3e-5,2e-4)
    bits = []
    for batch in val.split(32):
        x,_,y = shifted(batch)
        bits.append(np.asarray(-mx.log2(mx.take_along_axis(get(x),y.T[...,None],-1)[...,0])))
    bits = np.concatenate(bits).astype(float)
    assert np.isfinite(bits).all()
    ids,t,opts,gold = fixture
    # Select prompt boundary first. No choice or gold IDs enter the model.
    rows = []
    for j in range(0,len(ids),32):
        b = mx.array(ids[j:j+32].T)
        ix = mx.array(t[j:j+32].astype(np.int32))
        pred = get(b)[mx.arange(32),ix]
        if j==0:
            altered = mx.where(mx.arange(64)[:,None]>ix[None,:],313,b)
            compare(pred,get(altered)[mx.arange(32),ix],4e-6,0)
        rows.append(np.asarray(pred))
    for tag,hit in zip(("vocab","choice"),outcomes(np.concatenate(rows),opts,gold)):
        strict = hit.reshape(4,128,4).all(-1)
        print(arm,tag,hit.sum(),"strict",strict.sum(),strict.sum(1),flush=True)
    return bits


def main(data,sha,lt_sha):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    # Negative control for the old choice-index / token-ID confusion.
    v,c = outcomes(np.eye(10)[[7,1]],np.array([[5,7],[5,7]]),np.array([1,1]))
    assert v.tolist()==c.tolist()==[True,False]
    check_lt("lt")
    for arm in ("exit","entry","product_exit"):
        check(arm)
    val,lengths = validation(data)
    fixture = graphs(restore(data/"r95full/bpe.json"))
    path = data/"r97exit/exits.npz"
    lt = data/"r96lt/exits.npz"
    assert digest(path)==sha and digest(lt)==lt_sha
    p = mx.load(str(path))
    template = model("exit").params
    assert set(p)==set(template) and all(p[k].shape==v.shape for k,v in template.items())
    base = measure(mx.load(str(lt)),"lt",val)
    assert abs(base.sum()/262007-2.10127558)<2e-6
    for arm in ("exit","entry","product_exit"):
        bits = audit(p,arm,val,fixture)
        print(arm,"BPB",bits.sum()/262007,flush=True)
        if arm=="exit":
            clean = bits
            report(bits-base,lengths)
        else:
            if arm=="entry":
                assert np.max(np.abs(bits[:,:16]-clean[:,:16]))<.002
            report(bits-clean,lengths)
        mx.clear_cache()


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
