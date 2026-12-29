"""Same three France prompts and greedy decoding as cfn_quality."""
import sys
from pathlib import Path
import mlx.core as mx
from scripts.cfn_quality import prompts,restore,digest,compare
from scripts.srn_r96 import check, probabilities, model

data=Path(sys.argv[1])/"r96lt"
mx.set_cache_limit(48<<20)
check("lt",4)
assert digest(data/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
assert digest(data/"exits.npz")=="8f057e8fb6b50e875efeb69b67917594ff3c48429351bea22ac9d89d11686d4d"
tok=restore(data/"bpe.json")
p=mx.load(str(data/"exits.npz"))
fresh=model("lt").params
assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in fresh.items()}
for q in prompts[:3]:
    ids=[1015]+tok.encode(q)
    n=len(ids)
    assert n+24<=64
    for i in range(24):
        x=mx.array(ids+[0]*(64-len(ids)))[:,None]
        dist=probabilities(p,x,"lt",4)[0,len(ids)-1]
        compare(dist.sum(),mx.array(1.),6e-6,0)
        if not i:
            assert mx.abs(dist-probabilities(fresh,x,"lt",4)[0,n-1]).max().item()>1e-4
        ids.append(dist.argmax().item())
    replay=mx.array(ids+[313]*(64-len(ids)))[:,None]
    assert probabilities(p,replay,"lt",4)[0,n-1:n+23].argmax(-1).tolist()==ids[n:]
    print(repr(q),"->",repr(tok.decode(ids[n:])))
print("PASS weight intervention and causal replay with changed suffix")
