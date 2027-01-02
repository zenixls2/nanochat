"""R212 archival and warm greedy latency audit. No training or calibration."""
import sys
from pathlib import Path
from time import perf_counter
import mlx.core as mx
import numpy as np
import torch
from nanochat import cfn_lossless as codec
from nanochat.cfn_wide import predict
from scripts import cfn212_full as full
from scripts.cfn107_audit import load,validation,restore,cfn
from scripts.cfn_quality import prompts


def main(data,out):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    full.screen.check()
    template,f=full.setup()
    src=data/"r212full/exits.npz"
    p=load(data,"r212full","ffbeb12adbcc19a6bac8695e19e5849bfe62f243c9bfa6bc911576211a4b6ea8",template)
    orig=f(p)
    mx.eval(orig)
    blob,groups=codec.encode(p)
    broken=bytearray(blob)
    broken[-1]^=1
    try:
        codec.decode(broken)
    except ValueError:
        pass
    else:
        raise AssertionError("corruption accepted")
    back=codec.decode(blob)
    assert back.keys()==p.keys()
    for k,v in back.items():
        assert v.shape==p[k].shape and v.tobytes()==np.asarray(p[k]).tobytes()
    total=sum(a.nbytes for a in back.values())
    header=len(blob)-sum(g[2] for g in groups)
    staged=total+header
    for tag,layout,size in groups:
        raw=sum(back[k].nbytes for k,_ in layout)
        staged+=size-raw
        print(tag,"raw",raw,"stored",size,"cumulative incl header",staged)
    assert staged==len(blob)<total==785104*4
    print("PASS all FP32 bits, corruption; NPZ",src.stat().st_size,"header",header,"archive",len(blob))
    out.mkdir(exist_ok=True)
    path=out/"r212.cfnl"
    if not path.exists():
        path.write_bytes(blob)
    assert path.read_bytes()==blob
    w=codec.load(path)
    assert w.keys()==orig.keys()
    assert all(np.asarray(w[k]).tobytes()==np.asarray(v).tobytes() for k,v in orig.items())
    run=mx.compile(predict)
    x=cfn.fixture()[0]
    changed=mx.concatenate([x[:31],(x[31:]+37)%1015])
    cfn.compare(run(w,x)[:,:31],run(w,changed)[:,:31],6e-6,0)
    assert mx.abs(run(w,x)-run(f(template),x)).max().item()>1e-4
    val,lengths=validation(data)
    bits=0.
    for batch in val.split(32):
        x,_,y=cfn.shifted(batch)
        a,b=run(orig,x),run(w,x)
        assert mx.array_equal(a.view(mx.uint32),b.view(mx.uint32)).item()
        bits+=np.asarray(-mx.log2(mx.take_along_axis(b,y.T[...,None],-1))).sum(dtype=float)
    assert abs(bits/lengths.sum()-1.8558402965244465)<2e-6
    print("PASS identical output bits",lengths.size,"x 1024 BPB",bits/lengths.sum(),flush=True)
    tok=restore(data/"r95full/bpe.json")
    @mx.compile
    def next_id(z,x,t):
        return predict(z,x[:,None])[0,t].argmax()
    def baseline(prefix):
        seq=prefix.copy()
        for _ in range(24):
            seq.append(next_id(orig,mx.array(seq+[0]*(64-len(seq))),mx.array(len(seq)-1)).item())
        return seq
    def fast(prefix):
        return codec.greedy(w,prefix,24)
    prefixes=[[1015]+tok.encode(q) for q in prompts]
    for prefix in prefixes:
        assert baseline(prefix)==fast(prefix)
    def timing(methods,decode):
        samples=np.zeros((60,2))
        for i in range(-4,60):
            for j in (i%2,1-i%2):
                start=perf_counter()
                result=methods[j](prefixes[i%len(prefixes)])
                if not decode:
                    mx.eval(result)
                elapsed=perf_counter()-start
                if i>=0:
                    samples[i,j]=elapsed
        print("baseline/packed",("tok/s" if decode else "load ms"),np.median(
            24/samples if decode else 1000*samples,axis=0),"packed wins",(samples[:,1]<samples[:,0]).sum())
    timing((lambda _:f(mx.load(str(src))),lambda _:codec.load(path)),False)
    timing((baseline,fast),True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
