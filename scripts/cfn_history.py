"""Training-prefix kernel energies only. No labels, evaluation data or optimizer."""
import numpy as np
import mlx.core as mx
from nanochat.cfn_wide import norm,ffn,read
from scripts.srn_r93_control import digest


def history(data,p):
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    ids=np.fromfile(cache,dtype="<u2",count=32*64).reshape(32,64).astype("i")
    ids[:,1:]=ids[:,:-1].copy()
    ids[:,0]=1015
    h=p["E"][mx.array(ids)]
    n=norm(h)
    w=mx.pad(n,[(0,0),(6,0),(0,0)])
    h=h+w[:,5:-1]@p["lag0"]
    for i in range(5):
        h=h+w[:,i:i+64]*p["near"][i]
    h=h+ffn(p,h,"0")
    for s in "123":
        u=norm(h)
        src=u@p["src"+s]
        clock=p["clock"+s]
        assert clock.shape==(4,4)
        out=read(src,clock,"phase")
        q,k,d,o,v=[a.reshape(32,64,4,-1).transpose(0,2,1,3)
                   for a in np.split(np.asarray(src,dtype=float),[16,32,48,64],-1)]
        k=1/(1+np.exp(-k))
        q=np.exp(q-q.max(-1,keepdims=True))
        q=q/q.sum(-1,keepdims=True)/np.sqrt(1+np.cumsum(k*k,2))
        phase=np.cumsum(3.12/(1+np.exp(-d-np.asarray(clock)[None,:,None,:])),2)
        address=phase+np.pi*np.tanh(o)
        kernel=np.tril((q[:,:,:,None]*k[:,:,None]*
                        np.cos(address[:,:,:,None]-phase[:,:,None])).sum(-1))
        ref=(kernel@v).transpose(0,2,1,3).reshape(32,64,96)
        np.testing.assert_allclose(ref,np.asarray(out),atol=2e-4,rtol=2e-4)
        for degree in (1,3):
            energy=kernel[:,:,32:]**(2*degree)
            mass=energy/energy.sum(-1,keepdims=True)
            count=1/(mass**2).sum(-1)
            distant=(mass*(np.arange(64)+16<=np.arange(32,64)[:,None])).sum(-1)
            assert np.isfinite(count).all() and count.min()>=1-1e-9 and count.max()<=64+1e-9
            print("training layer",s,"degree",degree,"median effective positions",
                  np.median(count,axis=(0,2)),"mean energy lag>=16",distant.mean(axis=(0,2)))
        h=h+mx.pad(u[:,:-1],[(0,0),(1,0),(0,0)])@p["lag"+s]+out@p["read"+s]
        h=h+ffn(p,h,s)


if __name__=="__main__":
    import sys
    from pathlib import Path
    from scripts.cfn107_audit import main,load,cfn
    data,pin=Path(sys.argv[1]),sys.argv[2]
    main(data,pin,"r108")
    frozen=load(data,"r108",pin,cfn.initial())
    history(data,cfn.expand(frozen,True))
