"""Final R224 frozen check, separate from training-path and speed screening."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import mlx.core as mx
from scripts.cfn224 import setup,diff,decode_times,ex,predict,validation,cfn,digest


def main(data,out):
    _,p,_,blob=setup(data)
    out.mkdir(exist_ok=True)
    path=out/"r212.cfnl2"
    if not path.exists():
        path.write_bytes(blob)
    assert path.read_bytes()==blob
    print("archive SHA",digest(path),flush=True)
    w=ex.load(path)
    mx.eval(w)
    assert w.keys()-p.keys()=={"lookup","normalized"}
    for k in p:
        assert not diff(p[k],w[k]),k
    assert not diff(w["normalized"],ex.norm(p["E"]))
    assert not diff(w["lookup"],ex.norm(p["E"])@p["lag0"])
    run=mx.compile(predict)
    # Call the same tile routine as the generation path, once for each
    # immutable 16-token block; the input is shifted before any model call.
    kernels=[mx.compile(lambda weights,ids,state,s=s:ex.tile(weights,ids,state,s,s+16))
             for s in (0,16,32,48)]
    def cached(weights,x):
        state=()
        out=[]
        for step in kernels:
            y,state=step(weights,x,state)
            out.append(y)
        return mx.concatenate(out,1)
    x=cfn.fixture()[0]
    q=cached(w,x)
    assert not diff(q,run(p,x))
    for t in (1,15,16,17,31,32,47,48,63):
        alt=mx.concatenate([x[:t],(x[t:]+37)%1015])
        assert not diff(q[:,:t],cached(w,alt)[:,:t])
    for k in ("glu0","src2","lag0","decoder"):
        muted=ex.prepare({**p,k:mx.zeros_like(p[k])})
        assert mx.abs(q-cached(muted,x)).max().item()>1e-5,k
    print("PASS 9 future cuts and FFN/Field/Lag/decoder interventions",flush=True)
    val,lengths=validation(data)
    for size in (32,1):
        bits=0.
        count=0
        for batch in val.split(size):
            x,_,y=cfn.shifted(batch)
            ref=run(p,x)
            prob=cached(w,x)
            assert not diff(ref,prob),(size,count)
            count+=prob.size
            bits+=np.asarray(-mx.log2(mx.take_along_axis(prob,y.T[...,None],-1))).sum(dtype=float)
        bpb=bits/lengths.sum()
        assert count==103680*1024 and abs(bpb-1.8558402965244465)<2e-6
        print("PASS batch",size,"probabilities",count,"bit differences 0 BPB",bpb,flush=True)
    # Compare the actual device-side next-token loop through every tile boundary.
    from nanochat.cfn_lossless import greedy as reference
    for i,n in enumerate((1,15,16,17,31,32,33,47,48,49,63)):
        prefix=[1015]+val[i,:n-1].tolist()
        assert reference(p,prefix,64-n)==ex.greedy(w,prefix,64-n)
    print("PASS 11 greedy boundary prefixes to 64",flush=True)
    samples=[]
    for _ in range(32):
        start=perf_counter()
        loaded=ex.load(path)
        mx.eval(loaded)
        samples.append(perf_counter()-start)
    print("warm CFNL2 load + tables ms",np.median(samples[2:])*1000,flush=True)
    decode_times(data,p,w)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
