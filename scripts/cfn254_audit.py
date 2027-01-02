"""One paired frozen comparison, ordered gradient lookup disabled at inference."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import torch
from scripts.cfn225_audit import model,gemma,load,validation,report,ex,baseline
from scripts.cfn229 import build,check


def main(data,control,bounded):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    raw,decode=build(233,107)
    check(raw,decode)
    val,lengths=validation(data)
    def measure(fn,p,original=None):
        run=mx.compile(fn)
        x=model.shifted(val[:2])[0]
        prob=run(p,x)
        for t in (1,16,31,48,63):
            alt=mx.concatenate([x[:t],(x[t:]+17)%1015])
            assert mx.abs(run(p,alt)[:,:t]-prob[:,:t]).max().item()<1e-5
        assert mx.abs(prob-run(dict(p,E=mx.zeros_like(p["E"])),x)).max().item()>1e-5
        rows=[]
        for batch in val.split(32):
            x,_,y=model.shifted(batch)
            assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
            q=run(p,x)
            if original is not None:
                assert mx.array_equal(q.view(mx.uint32),run(original,x).view(mx.uint32)).item()
            assert mx.abs(q.sum(-1)-1).max().item()<1e-5
            rows.append(np.asarray(-mx.log2(mx.take_along_axis(q,y.T[...,None],-1)[...,0])))
        bits=np.concatenate(rows).astype(float)
        assert bits.shape==lengths.shape and np.isfinite(bits).all()
        return bits

    scores={}
    for name,pin in (("r254a",control),("r254b",bounded),
                     ("r236a","c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9")):
        p=load(data,name,pin,raw)
        assert sum(v.size for v in p.values())==785104
        if name=="r236a":
            scores[name]=measure(baseline,decode(p))
            assert abs(scores[name].sum()/262007-1.8455742108277517)<2e-6
            continue
        path=data/name/"weights.cfnl2"
        blob=ex.archive(p)
        if not path.exists():
            path.write_bytes(blob)
        assert path.read_bytes()==blob
        back=ex.unpack(path.read_bytes())
        assert back.keys()==p.keys()
        assert all(mx.array_equal(a.view(mx.uint32),back[k].view(mx.uint32)).item() for k,a in p.items())
        scores[name]=measure(baseline,decode(back),decode(p))
        print("PASS",name,"CFNL2",len(blob),model.digest(path),"106168320 probabilities bitwise",flush=True)
    path=data.parents[1]/"Gemma4Compare/seed107/exits.npz"
    assert model.digest(path)=="92c68f5b216fec2c72afff6228017fc0ddb72a64cda2ae62e1498e9fccfc0624"
    g=mx.load(str(path))
    assert sum(v.size for v in g.values())==785104 and all(v.dtype==mx.float32 for v in g.values())
    scores["Gemma"]=measure(gemma,g)
    assert abs(scores["Gemma"].sum()/262007-1.832233657)<2e-6
    print("BPB",{k:v.sum()/262007 for k,v in scores.items()})
    for name in ("r254a","r236a","Gemma"):
        print("r254b minus",name)
        report(scores["r254b"]-scores[name],lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
