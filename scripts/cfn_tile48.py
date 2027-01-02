"""Frozen R233 selective Field generation. No updates, task routing or candidate restrictions."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from nanochat.cfn_phase48 import load_r236a
from scripts.cfn224 import ex,old,decode_times,diff
from scripts.cfn_precision import build,check,digest,predict,validation,shifted,report


def main(data):
    mx.set_cache_limit(48<<20)
    raw,decode=build(233)
    check(raw,decode)
    root=data/"r236a"
    assert digest(root/"exits.npz")=="c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9"
    p=decode(mx.load(str(root/"exits.npz")))
    path=root/"weights.cfnl2"
    bpe=data/"r95full/bpe.json"
    for fn,args in [(ex.load,(path,)),(load_r236a,(path,path)),(load_r236a,(bpe,bpe))]:
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError("wrong archive or tokenizer accepted")
    w=load_r236a(path,bpe)
    assert w.keys()-p.keys()=={"normalized","lookup","fused48"}
    assert all(not diff(v,w[k]) for k,v in p.items())
    full=mx.compile(predict)
    fused=mx.compile(lambda a,b:predict(a,b,"fused48"))
    steps=[mx.compile(lambda a,b,c,s=s:ex.tile(a,b,c,s,s+16)) for s in range(0,64,16)]
    def cached(a,b):
        parts=[]
        state=()
        for f in steps:
            out,state=f(a,b,state)
            parts.append(out)
        return mx.concatenate(parts,1)
    x=mx.array(np.random.default_rng(244).integers(0,1015,(64,2),dtype=np.int32))
    q=cached(w,x)
    for t in (1,15,16,17,31,32,47,48,63):
        alt=mx.concatenate([x[:t],(x[t:]+37)%1015])
        assert not diff(q[:,:t],cached(w,alt)[:,:t])
    for k in ("glu0","src2","lag0","decoder"):
        assert mx.abs(q-cached(ex.prepare(dict(w,**{k:mx.zeros_like(w[k])})),x)).max().item()>1e-5
    print("PASS release binding, weights, causality, FFN/Field/Lag/decoder interventions",flush=True)
    val,lengths=validation(data)
    for size in (32,1):
        bits=[]
        flips=changed=0
        peak=0.
        for batch in val.split(size):
            a,_,y=shifted(batch)
            ref=full(p,a)
            prob=cached(w,a)
            assert mx.isfinite(prob).all().item() and prob.min().item()>=0
            assert mx.abs(prob.sum(-1)-1).max().item()<1e-5
            changed+=int(diff(prob,fused(p,a)))
            flips+=(prob.argmax(-1)!=ref.argmax(-1)).sum().item()
            peak=max(peak,.5*mx.abs(prob-ref).sum(-1).max().item())
            bits.append([np.asarray(-mx.log2(mx.take_along_axis(v,y.T[...,None],-1)[...,0]),float)
                         for v in (ref,prob)])
        r,b=np.concatenate(bits,axis=1)
        assert r.shape==b.shape==lengths.shape and np.isfinite([r,b]).all()
        assert abs(r.sum()/262007-1.8455742108277517)<2e-6
        print("batch",size,"BPB",r.sum()/262007,b.sum()/262007,"flips",flips,"max TV",peak,
              "changed vs fused (bits or elements per diff)",changed,flush=True)
        report(b-r,lengths)
        assert not flips and peak<1e-4 and abs((b-r).sum()/262007)<1e-6
    for i,n in enumerate((1,15,16,17,31,32,33,47,48,49,63)):
        prefix=[1015]+val[i,:n-1].tolist()
        assert old.greedy(p,prefix,64-n)==ex.greedy(w,prefix,64-n)
    print("PASS 11 boundary continuations",flush=True)
    decode_times(data,p,w,"R233 full/fused tile")


if __name__=="__main__":
    main(Path(sys.argv[1]))
