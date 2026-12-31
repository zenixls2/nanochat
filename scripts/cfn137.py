"""Disposable tangent probes of R133, using only separated training windows."""
import json
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from scripts import cfn135 as proj
from scripts.cfn107_audit import load
from scripts.srn_r93_control import blocks,compare,digest
from nanochat.cfn_wide import predict,loss


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    mode=proj.cf.partition(data,"r133")
    assert mode==(data/"r133/head.bits").read_bytes()
    proj.check(mode)
    p=load(data,"r133","fbdd432412ea5a3ebbd4381f03c0991dae4a5feaf4e43607404092ea3c8a7306",proj.cf.initial(mode))
    z=proj.expand(p,mode)
    maps=[k for k,a in p.items() if a.ndim==3]
    assert len(maps)==20
    bpe=data/"r104full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    sizes=np.array([len(bytes.fromhex(v)) for v in json.loads(bpe.read_text())])
    cache=data/"r93control/train.u16"
    starts=np.arange(0,48000,125).reshape(128,3)
    assert len(np.unique(starts))==384
    def batches(j):
        for i in starts[:,j]:
            x,_,y=next(blocks(cache,int(i),int(i)+1,torch.Generator().manual_seed(83)))
            assert (np.asarray(x[0])==1015).all() and mx.array_equal(x[1:],y[:-1]).item()
            yield x,y
    grad=mx.compile(mx.grad(loss))
    g={k:mx.zeros_like(z[k]) for k in maps}
    for x,y in batches(0):
        d=grad(z,x,y)
        g={k:g[k]+d[k]/128 for k in maps}
        mx.eval(g)
    def norm(w):
        return sum((w[k]**2).sum() for k in maps).item()**.5
    inside=proj.expand({**p,**{k:a for k,a in proj.pull(p,mode,g).items() if k in maps}},mode)
    outside={k:g[k]-inside[k] for k in maps}
    assert norm(inside)>0 and norm(outside)>0
    np.testing.assert_allclose(norm(g)**2,norm(inside)**2+norm(outside)**2,rtol=1e-5)
    err=proj.pull(p,mode,outside)
    assert norm(err)<1e-5*norm(g)
    print("PASS orthogonal split, retained gradient energy",(norm(inside)/norm(g))**2)
    @mx.compile
    def score(w,x,y):
        return -mx.log2(mx.take_along_axis(predict(w,x),y.T[...,None],-1)).sum()
    def step(d,r):
        return {**z,**{k:z[k]-r*norm_z/norm_d*d[k] for k in maps}}
    norm_z=norm(z)
    grid=[0.,.0001,.001,.01]
    probes=[z]
    for d in (inside,outside):
        norm_d=norm(d)
        for r in grid[1:]:
            w=step(d,r)
            np.testing.assert_allclose(norm({k:w[k]-z[k] for k in maps}),r*norm_z,rtol=.001)
            probes.append(w)
    for w in probes:
        pr=predict(w,x)
        compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
        compare(pr[:,:31],predict(w,mx.concatenate([x[:31],(x[31:]+47)%1015]))[:,:31],6e-6,0)
        compare(score(w,x,y)*np.log(2.).item()/y.size,loss(w,x,y),2e-5,0)
    print("PASS input-only causal CE and equal distances; train batches only",flush=True)
    def evaluate(j,arms):
        rows=[[sizes[np.asarray(y)].sum(),*[score(w,x,y).item() for w in arms]] for x,y in batches(j)]
        a=np.array(rows).T
        assert np.isfinite(a).all() and a.shape==(1+len(arms),128)
        return a[0],a[1:]
    n,b=evaluate(1,probes)
    bp=b.sum(1)/n.sum()
    pick=[0]+[ids[np.argmin(bp[ids])] for ids in ([0,1,2,3],[0,4,5,6])]
    print("B grid BPB",bp,"selected indices",pick)
    n,c=evaluate(2,[probes[i] for i in pick])
    idx=np.random.default_rng(137).integers(128,size=(10000,128))
    print("C baseline, inside, outside",c.sum(1)/n.sum())
    for tag,v in zip(("inside","outside","outside minus inside gain"),(c[0]-c[1],c[0]-c[2],c[1]-c[2])):
        print(tag,v.sum()/n.sum(),np.quantile(v[idx].sum(1)/n[idx].sum(1),[.025,.975]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
