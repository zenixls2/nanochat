"""NNFT diagnostics on an ensemble around a frozen learned CFN."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.cfn_r104 import check,compare,initial
from scripts.srn_r93_control import digest
from nanochat.cfn_wide import predict


def moments(z):
    n=len(z)
    x,y=(z-z.mean(0)).T
    xx,yy,xy=(x*x).mean(),(y*y).mean(),(x*y).mean()
    k=n*n*((n+1)*((x*y)**2).mean()-(n-1)*(xx*yy+2*xy*xy))/((n-1)*(n-2)*(n-3))
    return np.array([xx*n/(n-1),yy*n/(n-1),xy*n/(n-1),k])


def main(data,root,pin):
    mx.set_cache_limit(48<<20)
    check()
    assert digest(root)==pin
    p=mx.load(str(root))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in initial().items()}
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    a=np.fromfile(cache,dtype="<u2",count=128).reshape(2,64).astype("i")
    a[:,0]=1015
    a[1,-16:]=a[0,-16:]
    x=mx.array(a.T)
    def response(w):
        prob=predict(w,x)[:,-1]
        return mx.log(prob[:,65])-mx.log(prob[:,66])
    f=mx.compile(response)
    clean=f(p)
    compare(clean,response(p),1e-5,1e-5)
    rng=np.random.default_rng(104)
    g=rng.standard_normal((16384,2))
    assert abs(moments(g)[-1])<.1
    np.testing.assert_allclose(moments(g),moments(g[:,::-1])[[1,0,2,3]],atol=1e-12)
    scales={k:mx.sqrt((v*v).mean()) for k,v in p.items()}
    mx.eval(scales)
    keys=sorted(p)
    @mx.compile
    def both(w,key):
        noise={k:scales[k]*mx.random.normal(w[k].shape,key=r)
               for k,r in zip(keys,mx.random.split(key,len(keys)))}
        return mx.stack([response({k:w[k]+e*noise[k] for k in keys}) for e in (.002,.004)])
    samples=[]
    for i in range(1024):
        samples.append(np.asarray(both(p,mx.random.key(104000+i))-clean,dtype=float))
    samples=np.asarray(samples)
    assert np.isfinite(samples).all()
    for j,e in enumerate((.002,.004)):
        z=samples[:,j]
        m=moments(z)
        assert m[0]*m[1]>=m[2]**2 and min(m[:2])>1e-14
        boot=np.array([moments(z[rng.integers(len(z),size=len(z))]) for _ in range(1000)])
        print("noise",e,"drift",z.mean(0),"C11 C22 C12 K1122",m,"K 95%",np.quantile(boot[:,-1],[.025,.975]),
              "contrast variance",m[0]+m[1]-2*m[2],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
