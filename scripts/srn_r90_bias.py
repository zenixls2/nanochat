"""Replace only output radii with training-only constants, holding Q/K fixed."""
import sys
from pathlib import Path
import torch
import numpy as np
import mlx.core as mx
from scripts.srn_climb import TRAIN,VAL,documents,digest,restore
from scripts.srn_r90 import verify,shifted,compare,predict,radius
from nanochat.srn_fusion import norm,transport,prior,fuse,layers,commit


def extract(p,x):
    state,evidence = None,[]
    for t in range(0,len(x),16):
        h,s = [],[]
        for v,d,slots,tail in layers(p,x[t:t+16],state,4,evidence=evidence,mode="fixed"):
            h.append(v)
            s.append(v+d)
        state = commit(state,slots,tail,mx.full((x.shape[1],),4))
        raw = mx.stack([mx.stack(s),mx.stack(h)],-2)
        yield t,norm(raw),radius(raw)


def read(p,x,avg,keep):
    result = []
    for t,v,r in extract(p,x):
        u = v[...,1,:]
        a = prior(p,u[0])[...,None]*transport(p,u)
        f,m = fuse(v+mx.where(keep,r,avg)*p["radius_out"],a,.125)
        z = mx.stack([f[...,0,:]@p["out"],f[...,1,:]@p["other"]],-2)
        z = z@p["E"].T+p["gate"][x[t:t+16].T%16][...,None,:]
        result.append((m[...,None]*mx.softmax(z,-1)).sum(-2))
    return mx.concatenate(result,1)


def main(data,sha):
    mx.set_cache_limit(48<<20)
    verify()
    root = data/"r90full"
    tr,val = (data/f"climbmix_{i:05d}.parquet" for i in (0,6542))
    assert digest(tr)==TRAIN and digest(val)==VAL and digest(root/"exits.npz")==sha
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    tok = restore(root/"bpe.json")
    p = mx.load(str(root/"exits.npz"))
    def sample(path,n,skip):
        docs,total = [],0
        for text in documents(path):
            if text.strip() not in skip:
                docs.append(text)
                total += len(text)
                if total>=300000:
                    break
        ids = tok.encode("\n".join(docs))[:n]
        assert len(ids)==n and max(ids)<1015
        return torch.tensor(ids).view(-1,64),set(t.strip() for t in docs)
    valid,held = sample(val,103680,set())
    assert len(tok.decode(valid.flatten().tolist()).encode())==262007
    train,_ = sample(tr,32768,held)
    stats = []
    for batch in train.split(32):
        x = shifted(batch)[0]
        stats.append(np.array(mx.concatenate([r for _,_,r in extract(p,x)],2)))
    radii = np.concatenate(stats,axis=1)
    avg = mx.array(radii.mean((1,2),keepdims=True))
    print("train mean and sd by depth/view",np.array(avg).squeeze(),radii.std((1,2)).squeeze())
    f = mx.compile(lambda x,k:read(p,x,avg,k))
    masks = [mx.array([a,b]).reshape(2,1) for a,b in ((True,True),(True,False),(False,True),(False,False))]
    for k in masks:
        pr = f(x,k)
        compare(pr.sum(-1),mx.ones(pr.shape[:-1]),3e-6,0)
        compare(pr[:,:35],f(mx.concatenate([x[:35],(x[35:]+1)%1015]),k)[:,:35],3e-6,0)
    compare(f(x,masks[0]),predict(p,x),3e-6,0)
    print("PASS output lift reference, mass, causal suffix",flush=True)
    totals = np.zeros(4)
    for batch in valid.split(32):
        x,_,y = shifted(batch)
        for i,k in enumerate(masks):
            totals[i] -= mx.log(mx.take_along_axis(f(x,k),y.T[...,None],-1)).sum().item()
    bits = totals/(262007*np.log(2))
    assert abs(bits[0]-2.11146135)<3e-6
    print("BPB intact, short varying, plain varying, both fixed",bits)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
