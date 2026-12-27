"""R90 local stability, evidence sensitivity and independent graph tuning."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from scripts.srn_r89_audit import jac,digest,restore,graphs
from scripts.srn_r90 import verify,forward,predict,compare,radius
from scripts.srn_r88_pairs import main as tune


def audit(data,out,sha):
    mx.set_cache_limit(48<<20)
    verify()
    root = data/"r90full"
    assert digest(root/"exits.npz")==sha
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p = mx.load(str(root/"exits.npz"))
    inputs = np.random.default_rng(8900).integers(1015,size=(64,8),dtype=np.int32)
    inputs[0] = 1015
    values = [jac(p,mx.array(inputs[:,i:i+1])) for i in range(8)]
    print("conditional J median min,median,max",np.median(values,axis=(0,1)),flush=True)
    x,t,_,_ = graphs(restore(root/"bpe.json"))
    def extract(ids,at):
        trace = []
        rows = list(forward(p,ids,mx.full((4,len(at)),4),trace=trace))
        raw = mx.stack([mx.concatenate([r[1] for r in trace[i::4]],1) for i in range(4)],2)
        ix = mx.arange(len(at)),at
        u = mx.concatenate([r[3] for r in rows],2).transpose(1,2,0,3)[ix]
        prob = mx.concatenate([(m[...,None]*mx.softmax(z,-1)).sum(-2) for _,m,z,_ in rows],1)
        return u,radius(raw[ix]),prob[ix]
    parts = []
    for j in range(0,len(x),32):
        ids,at = mx.array(x[j:j+32].T.copy()),mx.array(t[j:j+32],mx.int32)
        res = extract(ids,at)
        if not j:
            compare(res[2],predict(p,ids)[mx.arange(32),at],3e-6,0)
            changed = mx.where(mx.arange(64)[:,None]>at[None,:],(ids+61)%1015,ids)
            for a,b in zip(res,extract(changed,at)):
                compare(a,b,2e-5,1e-5)
        parts.append(tuple(map(np.array,res[:2])))
    for tag,col in zip(("direction","bounded radius"),zip(*parts)):
        v = np.concatenate(col)
        for edit in (2,3):
            print(tag,"irrelevant" if edit==2 else "swap",
                  np.sqrt(((v[::4]-v[edit::4])**2).mean(-1)).reshape(4,128,4).mean(1),flush=True)
    mx.clear_cache()
    tune(data,out,sha,"r90full")


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
