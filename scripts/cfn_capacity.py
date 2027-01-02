"""Frozen R233: final state spectra and training-suffix gradient alignment."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.cfn229 import build,check,digest,objective,heads,predict


def spectrum(src,clock,kernel):
    # Reconstruct final complex state in double precision with decay after each write.
    def split(a):
        return np.asarray(a,float).reshape(32,64,4,-1).transpose(0,2,1,3)
    q,k,d,o,v=map(split,mx.split(src,[48,96,144,192],-1))
    k=1/(1+np.exp(-k))
    theta=np.cumsum(3.12/(1+np.exp(-d-np.asarray(clock)[:,None,:])),2)
    cost=.5*k**4
    w=k*np.exp(np.cumsum(cost,2)-cost.sum(2,keepdims=True))
    state=(w*np.exp(1j*theta)).swapaxes(-1,-2)@v
    q=q[:,:, -1]
    q=np.exp(q-q.max(-1,keepdims=True))
    query=q/q.sum(-1,keepdims=True)/np.sqrt(1+(w*w).sum(2))
    phi=theta[:,:,-1]+np.pi*np.tanh(o[:,:,-1])
    final=((query*np.exp(-1j*phi))[...,None]*state).real.sum(-2)
    ref=np.asarray(kernel,float).reshape(32,4,64,64)[:,:,-1:, :]@v
    np.testing.assert_allclose(final,ref.squeeze(-2),atol=2e-4,rtol=2e-4)
    s=np.linalg.svd(np.concatenate([state.real,state.imag],-2),compute_uv=False)**2
    assert np.isfinite(s).all() and (s.sum(-1)>0).all()
    return np.stack([s.sum(-1)**2/(s*s).sum(-1),
                     (np.cumsum(s,-1)<.95*s.sum(-1,keepdims=True)).sum(-1)+1],-1)


def main(data):
    mx.set_cache_limit(48<<20)
    template,decode=build(233)
    check(template,decode)
    path=data/"r236a/exits.npz"
    assert digest(path)=="c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9"
    p=mx.load(str(path))
    assert {k:(a.shape,a.dtype) for k,a in p.items()}=={k:(a.shape,a.dtype) for k,a in template.items()}
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    ids=np.fromfile(cache,"<u2",64*2048,offset=2*98304000).reshape(64,32,64)
    assert ids.max()<1015
    grad=mx.compile(mx.value_and_grad(lambda a,x,y:objective(decode(a),x,y)))
    groups=[sorted(k for k in p if k.startswith(prefix)) for prefix in
            (("src","read","clock"),("glu","down"))]
    spectra,stats=[],[]
    for i,batch in enumerate(ids):
        y=mx.array(batch.T.astype("i"))
        x=mx.concatenate([mx.full((1,32),1015,mx.int32),y[:-1]])
        loss,g=grad(p,x,y)
        if i<8:
            src,ker=[],[]
            z=decode(p)
            heads(dict(z,_src_trace=src,_read_trace=ker),x)
            assert len(src)==len(ker)==3
            spectra.append([spectrum(a,z["clock"+str(j)],b) for j,(a,b) in enumerate(zip(src,ker),1)])
            ref=-mx.log(mx.take_along_axis(predict(z,x),y.T[...,None],-1)).mean()
            assert abs(loss.item()-ref.item())<2e-5
        vectors=[np.concatenate([np.asarray(g[k],float).flatten() for k in keys]) for keys in groups]
        if i%2==0:
            prev=vectors
        else:
            stats.append([[(a*b).mean(),((a*a+b*b)*.5).mean()] for a,b in zip(prev,vectors)])
    print("PASS frozen training suffix, explicit final read and NLL; layer median PR / rank95",
          np.median(spectra,axis=(0,2,3)))
    stats=np.asarray(stats)
    assert np.isfinite(stats).all()
    print("Field / FFN counts",[len(a) for a in vectors],"mean cross and squared gradients per parameter",stats.mean(0))
    diff=stats[:,0,0]-stats[:,1,0]
    print("Field minus FFN cross",diff.mean(),"95%",np.quantile(
        np.random.default_rng(242).choice(diff,(10000,len(diff))).mean(1),[.025,.975]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
