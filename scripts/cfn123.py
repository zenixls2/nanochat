"""Training-prefix sensitivity only. No validation labels or optimizer."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.cfn107_audit import load,cfn
from scripts.cfn_nnft import moments,digest
from nanochat.cfn_wide import heads,predict


def fisher(d):
    # Pull back the categorical Fisher metric via sqrt-probability coordinates.
    v=np.linalg.eigvalsh(d@d.T)
    assert v.min()>-1e-9 and v.sum()>1e-12
    w=np.maximum(v,0)/v.sum()
    return [v.sum(),np.log1p(len(v)*w).mean(),1/(w@w)]


def probe(p,mode,x):
    z=cfn.expand(p,mode)
    rng=np.random.default_rng(123)
    # Eight common orthonormal directions on the 47 remote input embeddings.
    q=np.linalg.qr(rng.normal(size=(47*96,8)))[0].T.reshape(8,47,96)
    delta=np.pad(q,((0,0),(1,16),(0,0))).astype("f")
    assert not delta[:,-16:].any() and not delta[:,0].any()
    dirs=mx.array(np.concatenate([delta,-delta]))
    @mx.compile
    def response(a,step):
        return predict(z,mx.broadcast_to(a,(64,16)),embedding_delta=step*dirs)[:,-1]
    base=np.asarray(predict(z,x)[:,-1],float)
    assert base.shape==(32,1024) and np.allclose(base.sum(1),1)
    a=mx.broadcast_to(x[:,:1],(64,16))
    local=heads(z,a,embedding_delta=dirs)[1][:,-1,0]
    cfn.compare(local,mx.broadcast_to(local[:1],local.shape),1e-6,0)
    np.testing.assert_allclose(np.asarray(response(x[:,:1],mx.array(0.)))[0],base[0],atol=1e-5)
    stats=[]
    for i in range(32):
        row=[]
        for step in (.02,.01):
            b=np.asarray(response(x[:,i:i+1],mx.array(step)),float)
            assert (b>=0).all() and np.allclose(b.sum(1),1)
            d=(np.sqrt(b[:8])-np.sqrt(b[8:]))/step
            row.append(fisher(d))
        stats.append(row)
    stats=np.asarray(stats)
    print("Fisher",mode,"trace, normalized logdet, participation; median at .02 and .01",
          np.median(stats,axis=0),"median relative change",
          np.median(abs(stats[:,1]/stats[:,0]-1),axis=0),flush=True)
    return stats[:,1]


def ensemble(p,mode,x):
    scales={k:mx.sqrt(mx.mean(a*a)) for k,a in p.items()}
    mx.eval(scales)
    def read(w):
        prob=predict(cfn.expand(w,mode),x)[:,-1]
        return mx.log(prob[:,65])-mx.log(prob[:,66])
    clean=read(p)
    keys=sorted(p)
    @mx.compile
    def draw(w,key,step):
        noise={k:mx.random.normal(w[k].shape,key=r) for k,r in zip(keys,mx.random.split(key,len(keys)))}
        return read({k:w[k]+step*scales[k]*noise[k] for k in keys})
    cfn.compare(draw(p,mx.random.key(0),mx.array(0.)),clean,1e-5,1e-5)
    z=np.array([np.asarray(draw(p,mx.random.key(123000+i),mx.array(.002))-clean,float)
                for i in range(1024)])
    assert np.isfinite(z).all()
    rng=np.random.default_rng(123)
    boot=np.array([moments(z[ix]) for ix in rng.integers(1024,size=(1000,1024))])
    print("NNFT",mode,"C11 C22 C12 K1122",moments(z),"K 95%",
          np.quantile(boot[:,3],[.025,.975]),flush=True)


def main(data):
    mx.set_cache_limit(48<<20)
    path=data/"r93control/train.u16"
    assert digest(path)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    raw=np.fromfile(path,dtype="<u2",count=32*64).reshape(32,64).astype("i")
    assert raw.max()<1015
    ids=np.concatenate([np.full((32,1),1015,"i"),raw[:,:63]],1)
    pair=ids[:2].copy()
    pair[1,-16:]=pair[0,-16:]
    assert np.array_equal(pair[0,-16:],pair[1,-16:]) and not np.array_equal(pair[0],pair[1])
    np.testing.assert_allclose(moments(np.tile([[-1.,-1.],[1.,1.]],(2,1))),[4/3]*3+[-32/3])
    np.testing.assert_allclose(fisher(np.eye(8)),[8,np.log(2),8])
    for name,pin in (
        ("r120","32f70183b1f9967e8d97ea0b172cef9a39ac977f6abb30d3df02efd8a447a6c7"),
        ("r121","ef258bafaa6735a700ab2a045e3c4f9f6baddc94b9764b9434e75cbfb6f21c96"),
        ("r122","f9c08279ffbe5b9711448846d216c8dadc6af32be82baab891cd0fb97b4dc408")):
        mode,cool,adamw=cfn.config(name)
        cfn.check(mode,cool,adamw)
        p=load(data,name,pin,cfn.initial(mode))
        cfn.precision(p,mx.array(ids[:2].T),mode)
        values=probe(p,mode,mx.array(ids.T))
        if name=="r120":
            baseline=values
        else:
            print(name,"paired increases over R120",(values>baseline).sum(0),flush=True)
        ensemble(p,mode,mx.array(pair.T))


if __name__=="__main__":
    main(Path(sys.argv[1]))
