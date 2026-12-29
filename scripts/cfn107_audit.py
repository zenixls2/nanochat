"""Compare locked language endpoints on exactly the same validation windows."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import torch
from scripts import cfn107 as cfn, srn_r96 as lt
from scripts.srn_r102_audit import evaluate,validation,graphs,restore,outcomes,report


def load(data,name,pin,template):
    path=data/name/"exits.npz"
    assert lt.digest(path)==pin
    p=mx.load(str(path))
    assert p.keys()==template.keys()
    assert all(v.shape==template[k].shape and v.dtype==mx.float32 for k,v in p.items())
    return p


def main(data,pin,name="r107"):
    multi={"r107":False,"r108":True,"r109":"cyclic","r110":"cyclic","r111":"lift","r112":"heads"}[name]
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    cfn.check(multi,name in ("r110","r111","r112"))
    lt.check("lt")
    vocab,choice=outcomes(np.array([[.1,.6,.3],[.4,.4,.2],[.6,.1,.3]]),
                          np.array([[0,1],[1,2],[1,2]]),np.array([1,0,1]))
    assert vocab.tolist()==[True,False,False] and choice.all()
    p=load(data,name,pin,cfn.initial())
    baseline=load(data,"r96lt","8f057e8fb6b50e875efeb69b67917594ff3c48429351bea22ac9d89d11686d4d",
                  lt.model("lt").params)
    val,lengths=validation(data)
    x,_,_=lt.shifted(val[:8])
    cfn.precision(p,x,multi)
    z=cfn.expand(p,multi)
    fixture=graphs(restore(data/"r95full/bpe.json"))
    bits=evaluate(name,lambda a:cfn.predict(z,a),val,fixture)
    base=evaluate("LT",lambda a:lt.probabilities(baseline,a,"lt",4),val,fixture)
    assert abs(base.sum()/lengths.sum()-2.1012755931671285)<2e-6
    assert abs(bits.sum()/lengths.sum()-cfn.score(z,val,3,16)[0])<2e-6
    print(name,"minus LT")
    report(bits-base,lengths)
    static=evaluate("no phase",lambda a:cfn.predict(z,a,"static"),val,fixture)
    print("no phase minus",name)
    report(static-bits,lengths)
    if multi is True or multi=="lift":
        for key in ("E","decoder"):
            sv=np.linalg.svd(np.asarray(z[key],dtype=float),compute_uv=False)
            print(key,"rank @1e-5",int((sv>sv[0]*1e-5).sum()),"participation",
                  (sv**2).sum()**2/(sv**4).sum())
        linear=dict(z)
        del linear["decoder"]
        raw=evaluate("linear decoder",lambda a:cfn.predict(linear,a),val,fixture)
        print("linear minus lifted")
        report(raw-bits,lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
