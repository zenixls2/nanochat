"""Local regression on training windows only. No model updates or exports."""
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
import mlx.core as mx
import torch
from scripts.srn_climb import TRAIN, VAL, documents, digest, restore
from scripts.cfn107_audit import load
from scripts import cfn107 as cf
from nanochat.cfn_wide import norm, loss, route_id, feed
from nanochat.srn_metal import glu
from nanochat.srn_backprop import schedule


def windows(data,large=False,paired=False):
    train,val=(data/f"climbmix_{i:05d}.parquet" for i in (0,6542))
    assert digest(train)==TRAIN and digest(val)==VAL
    bpe=data/"r95full/bpe.json"
    cache=data/"r93control/train.u16"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    tok=restore(bpe)
    def key(t):
        return sha256(t.strip().encode()).digest()
    excluded=set()
    n=0
    for text in documents(val):
        excluded.add(key(text))
        n+=len(text)
        if n>=300000:
            break
    groups=[{},{}]
    sizes=[1024,1024] if paired else [4096 if large else 512,512]
    offset=eligible=0
    with cache.open("rb") as src:
        for text in documents(train):
            k=key(text)
            if k in excluded:
                continue
            ids=np.array(tok.encode(("\n" if offset else "")+text),dtype="<u2")
            assert src.read(ids.nbytes)==ids.tobytes()
            start=(-offset)%64
            offset+=len(ids)
            assert offset<=98304000
            index=k[0]>>7
            g=groups[index]
            if start+64<=len(ids):
                eligible+=(len(ids)-start)//64
                if len(g)<sizes[index] and k not in g:
                    g[k]=ids[start:start+64].copy()
            if list(map(len,groups))==sizes:
                break
    assert not groups[0].keys() & groups[1].keys() and list(map(len,groups))==sizes
    print("PASS train replay groups",sizes,"max shares",[1/i for i in sizes],"aligned fraction",eligible*64/offset,
          "sample fraction",64*sum(sizes)/offset,flush=True)
    return np.stack([v for g in groups for v in g.values()]).astype("i")


def features(data,name,pin,rows):
    mode=cf.partition(data,name)
    assert mode==(data/name/"head.bits").read_bytes()
    cf.check(mode,True,False)
    p=load(data,name,pin,cf.initial(mode))
    z=cf.expand(p,mode)
    assert sum(a.size for a in p.values())==122144
    for i_batch,batch in enumerate(np.split(rows,len(rows)//32)):
        y=mx.array(batch.T)
        x=mx.concatenate([mx.full((1,32),1015),y[:-1]])
        h=z["E"][x.T]
        n=norm(h)
        w=mx.pad(n,[(0,0),(6,0),(0,0)])
        h=h+w[:,5:-1]@z["lag0"]
        for i in range(5):
            h=h+w[:,i:i+64]*z["near"][i]
        a=glu(norm(h)@z["glu0"])
        if "routes" in z:
            a=mx.take_along_axis(a,z["routes"][route_id(norm(h))],-1)
        def total(delta):
            return y.size*loss(z,x,y,local_delta=delta)
        grad=mx.grad(total)(mx.zeros_like(h))
        if i_batch==0:
            cf.compare(a@z["down0"],feed(z,h,"0",n),1e-5,1e-5)
            cf.compare(total(mx.zeros_like(h)),y.size*loss(z,x,y),1e-5,0)
            direct=mx.grad(lambda d:y.size*loss(dict(z,down0=d),x,y))(z["down0"])
            cf.compare(a.reshape(-1,384).T@grad.reshape(-1,96),direct,2e-3,1e-3)
            np.testing.assert_allclose(dense(np.asarray(p["down0"]).reshape(384,12)),
                                       np.asarray(z["down0"]),rtol=1e-6)
        yield np.asarray(a).reshape(-1,384),-np.asarray(grad).reshape(-1,96)


def dense(w):
    blocks=w.reshape(8,48,12)
    return np.block([[(-1)**((r&c).bit_count())*blocks[(c-r)%8]
                      for c in range(8)] for r in range(8)])/np.sqrt(8.)


def fit(stream,n):
    gram=np.zeros((384,384))
    rhs=np.zeros((384,96))
    e2=0.
    # Preserve the original 32768-row GEMM and reduction order: Adam's
    # normalized updates amplify even FP64 roundoff in the normal equations.
    assert n%32768==0
    for _ in range(n//32768):
        a,t=(np.concatenate(part).astype(float) for part in zip(*(next(stream) for _ in range(16))))
        gram+=a.T@a
        rhs+=a.T@t
        e2+=(t*t).sum()
    scale=np.sqrt(e2/n)
    gram/=n
    if n==32768:
        rhs=a.T@(t/scale)/n
    else:
        rhs/=n*scale
    del a,t
    h,y=(np.concatenate(parts) for parts in zip(*stream))
    y=y.astype(float)/scale
    assert h.shape==(32768,384)
    lam=.01*np.trace(gram)/384
    def solve(g,b):
        l=np.linalg.cholesky(g+lam*np.eye(384))
        return np.linalg.solve(l.T,np.linalg.solve(l,b))
    u=solve(gram,rhs)
    g,b=np.zeros_like(gram),np.zeros((384,12))
    for c in range(8):
        r=(c-np.arange(8))%8
        ix=(48*r[:,None]+np.arange(48)).ravel()
        s=np.repeat([(-1)**(int(i)&c).bit_count() for i in r],48)/np.sqrt(8.)
        g+=gram[np.ix_(ix,ix)]*s[:,None]*s
        b+=rhs[ix,12*c:12*c+12]*s[:,None]
    np.testing.assert_allclose(np.trace(g),np.trace(gram))
    c=solve(g,b)
    reg=g+lam*np.eye(384)
    t=np.zeros_like(c)
    m=v=0.
    for i in range(1,257):
        d=2*(reg@t-b)
        m=.9*m+.1*d
        v=.999*v+.001*d*d
        lr=schedule(i)
        t-=.32*lr*(.3+70*lr)*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
    weights=[dense(t),dense(c),u]
    f=np.array([1+((gram@w-2*rhs)*w).sum()+lam*(w*w).sum() for w in weights])
    assert np.all(np.diff(f)<=1e-10)
    np.testing.assert_allclose(f[0]-f[1],((t-c)*(reg@(t-c))).sum(),atol=1e-10)
    np.testing.assert_allclose(f[1]-f[2],((weights[1]-u)*((gram+lam*np.eye(384))@(weights[1]-u))).sum(),atol=1e-10)
    print("A lambda, F(T,C,U)",lam,f,flush=True)
    def energy(x):
        return (x*x).reshape(512,-1).sum(1)
    e=[energy(h@w-y) for w in weights]
    return np.stack([e[0]-e[1],e[1]-e[2],energy(y)],1)


def main(data):
    torch.set_num_threads(1)
    mx.set_cache_limit(48<<20)
    large=sys.argv[2:]==["large"]
    rows=windows(data,large)
    runs=[]
    for name,pin in [("r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471"),
                     ("r175","c91d63cc3e9cd511252ccb8ed692592abfa191cae8e33fbfc706c9629915ccd0")]:
        print(name,flush=True)
        if large:
            small=np.concatenate([rows[:512],rows[-512:]])
            replay=fit(features(data,name,pin,small),32768)
            expected=[.00092339,-.01090635] if name=="r161" else [.00053119,-.00857213]
            np.testing.assert_allclose(replay[:,:2].sum(0)/replay[:,2].sum(),expected,atol=2e-7)
            print("PASS original 512+512 replay",flush=True)
        runs.append(fit(features(data,name,pin,rows),(len(rows)-512)*64))
    def ratios(x):
        return x[...,:2]/x[...,2:]
    pair=np.stack(runs,1)
    base=ratios(pair.sum(0))
    rng=np.random.default_rng(178)
    boot=np.concatenate([ratios(pair[rng.integers(512,size=(100,512))].sum(1)) for _ in range(100)])
    assert np.isfinite(boot).all()
    print("B T-C, C-U R161/R175",base,"delta",base[1]-base[0],
          "paired 95%",np.quantile(boot[:,1]-boot[:,0],[.025,.975],axis=0))


if __name__=="__main__":
    main(Path(sys.argv[1]))
