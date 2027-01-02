"""R262 with a shorter Adam second moment. No validation access."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,check
from scripts.cfn228_rss import batches,digest,fit,objective,optimizer,schedule
from nanochat.cfn_grouped import rate


def short_update(template):
    _,flat,view=optimizer(template)
    @mx.compile
    def update(w,m,v,g,lr,c1,c2):
        grad=flat(g)
        first=.9*m+.1*grad
        second=.95*v+.05*mx.square(grad)
        delta=rate(lr,True)*(first/c1)/(mx.sqrt(second/c2)+1e-8)
        return view(flat(w)-delta),first,second
    return update,flat,view


def verify():
    rng=np.random.default_rng(266)
    w={"a":mx.zeros((3,4)),"b":mx.zeros(9)}
    update,flat,view=short_update(w)
    m=v=mx.zeros(21)
    ref=np.zeros(21)
    first=second=np.zeros(21)
    for i in range(1,65):
        g=rng.normal(size=21).astype("f")
        g[:i%21]=0
        g[0]=0
        lr=.01
        c1,c2=1-.9**i,1-.95**i
        w,m,v=update(w,m,v,view(mx.array(g)),mx.array(lr),mx.array(c1),mx.array(c2))
        first=.9*first+.1*g
        second=.95*second+.05*g.astype(float)**2
        ref-=.0032*(first/c1)/(np.sqrt(second/c2)+1e-8)
        for a,b in ((flat(w),ref),(m,first),(v,second)):
            np.testing.assert_allclose(np.asarray(a),b,rtol=3e-5,atol=2e-7)
    t=np.arange(1,48001)
    r=.9**2/.95
    bound=np.sqrt(.2*(1-.95**t)*(1-r**t)/((1-.9**t)**2*(1-r)))
    largest=max(rate(schedule(i),True) for i in range(1,48001))*bound.max()
    assert largest<.00373 and flat(w)[0].item()==0
    print("PASS Adam .95 reference; real arithmetic component bound",largest,flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    assert out.name=="r266"
    mx.set_cache_limit(48<<20)
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p,decode=build(262,107)
    check(p,decode)
    verify()
    assert "torch" not in sys.modules
    mx.clear_cache()
    fit(out,p,lambda w,x,y:objective(decode(w),x,y),batches(cache),short_update=short_update)
