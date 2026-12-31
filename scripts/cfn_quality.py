"""Frozen, unrestricted greedy continuations. No reference answers or reranking."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from scripts.cfn_r104 import check, initial, predict, compare
from scripts.srn_bpe import restore
from scripts.srn_climb import digest

prompts = ("What is the capital of France?", "Q: What is the capital of France?\nA:",
           "The capital of France is", "The capital of Italy is",
           "The capital of Japan is", "The sky is", "Two plus two equals")


def run(p,tok,prompts=prompts):
    ids=[[1015]+tok.encode(q) for q in prompts]
    start=list(map(len,ids))
    assert max(start)+24<=64
    for step in range(24):
        x=mx.array(np.array([s+[0]*(64-len(s)) for s in ids],np.int32).T)
        at=mx.array([len(s)-1 for s in ids])
        dist=predict(p,x)[mx.arange(len(ids)),at]
        compare(dist.sum(-1),mx.ones((len(ids),)),6e-6,0)
        if step==0:
            for i,s in enumerate(ids):
                compare(dist[i],predict(p,mx.array(s)[:,None],"scan")[0,-1],2e-5,1e-4)
            assert mx.max(mx.abs(dist-predict(initial(),x)[mx.arange(len(ids)),at])).item()>1e-4
            print("PASS cropped scan and weight intervention")
        for s,j in zip(ids,dist.argmax(-1).tolist()):
            s.append(j)
    for q,s,n in zip(prompts,ids,start):
        # Independently replay the entire generated suffix with the causal scan.
        replay=predict(p,mx.array(s[:-1])[:,None],"scan")[0,n-1:]
        assert replay.argmax(-1).tolist()==s[n:]
        print(repr(q),"->",repr(tok.decode(s[n:])),flush=True)


if __name__=="__main__":
    mx.set_cache_limit(48<<20)
    check()
    data=Path(sys.argv[1])
    bpe=data/"r104full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    for name,pin in [
        ("r104full/exits.npz","379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8"),
        ("r104joint/joint.npz","79ee3a813746af223c76c075c60c40e4ec8d57b7660486c812c1f812ee87e3db")]:
        assert digest(data/name)==pin
        print(name,pin)
        run(mx.load(str(data/name)),restore(bpe))
