"""Warm single-sequence greedy decoding, synchronized at each output."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import mlx.core as mx
from scripts.cfn_quality import prompts,restore,digest,compare,check,initial,predict
from scripts import srn_r96 as lt


def prepare(path,pin,read,fresh,prefix):
    assert digest(path)==pin
    p=mx.load(str(path))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in fresh.items()}
    @mx.compile
    def step(w,x,at):
        return mx.argmax(read(w,x)[0,at])
    def inputs(ids,pad=0):
        return mx.array(ids+[pad]*(64-len(ids)))[:,None]
    x=inputs(prefix)
    n=len(prefix)
    first=read(p,x)[0,n-1]
    compare(first.sum(),mx.array(1.),6e-6,0)
    assert mx.abs(first-read(fresh,x)[0,n-1]).max().item()>1e-4
    def generate():
        seq=prefix.copy()
        start=perf_counter()
        for i in range(24):
            seq.append(step(p,inputs(seq),mx.array(len(seq)-1)).item())
            if i==0:
                t=perf_counter()
        end=perf_counter()
        return seq,(1000*(t-start),23/(end-t),24/(end-start))
    seq,_=generate()
    replay=read(p,inputs(seq,313))[0,n-1:n+23]
    assert replay.argmax(-1).tolist()==seq[n:]
    print("PASS causal replay and weight control",path.name,pin,flush=True)
    return generate,seq


data=Path(sys.argv[1])
mx.set_cache_limit(48<<20)
check()
lt.check("lt")
bpe=data/"r104full/bpe.json"
assert digest(bpe)==digest(data/"r96lt/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
tok=restore(bpe)
prefix=[1015]+tok.encode(prompts[0])
assert len(prefix)+24<=64
print(mx.default_device(),prompts[0],len(prefix),"inputs including BOS")
arms=[
    prepare(data/"r96lt/exits.npz","8f057e8fb6b50e875efeb69b67917594ff3c48429351bea22ac9d89d11686d4d",
            lambda p,x:lt.probabilities(p,x,"lt",4),lt.model("lt").params,prefix),
    prepare(data/"r104full/exits.npz","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8",
            predict,initial(),prefix),
    prepare(data/"r104joint/joint.npz","79ee3a813746af223c76c075c60c40e4ec8d57b7660486c812c1f812ee87e3db",
            predict,initial(),prefix)]
samples=[[] for _ in arms]
for i in range(63):
    for j in range(3):
        k=(i+j)%3
        generate,expected=arms[k]
        seq,row=generate()
        assert seq==expected
        if i>=3:
            samples[k].append(row)
for label,rows,(_,seq) in zip(("R96 LT","R104 full","R104 joint"),samples,arms):
    print(label,repr(tok.decode(seq[len(prefix):])),"n",len(rows),
          "p10/50/90 rows; first ms, decode tok/s, overall tok/s",
          np.percentile(rows,[10,50,90],axis=0).round(3))
