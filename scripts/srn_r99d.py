"""R99-D. Frozen, local edge interventions on the last R98 belief update."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_compat import forward, independent
from scripts.srn_r98 import check, model, shifted, compare, probabilities
from scripts.srn_r97 import digest
from scripts.srn_r96_paired import validation, report


def read(p,x,arm,mode="metal",record=None):
    r,z = forward(p,x,mode,audit=arm,transitions=record)
    return (r[...,None]*mx.softmax(z,-1)).sum(-2)


def verify(p,arms):
    check()
    x,_,_ = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(99)))
    trace,rec = [],[]
    ref = probabilities(p,x,"metal",trace)
    compare(ref,read(p,x,"base",record=rec),1e-6,0)
    for j,(b,T,h) in enumerate(rec):
        idx = j+j//4
        compare(b,trace[idx][0],1e-6,0)
        compare((b[...,None,:]@T)[...,0,:],trace[idx+1][0],1e-6,0)
        compare(T.sum(-1),mx.ones_like(b),1e-6,0)
        assert T.min().item()>=0
    for arm in arms:
        tr = []
        forward(p,x,trace=tr,audit=arm)
        q = read(p,x,arm)
        compare(q.sum(-1),mx.ones_like(q[...,0]),5e-6,0)
        compare(q,read(p,x,arm,"ref"),5e-5,5e-4)
        for cut in (13,16,49):
            alt = mx.concatenate([x[:cut],(x[cut:]+1)%1015])
            compare(q[:,:cut],read(p,alt,arm)[:,:cut],6e-6,0)
        b,T,_ = rec[3]
        if arm in ("carry","skip","last"):
            target = b if arm=="skip" else independent(trace[4][0])
            if arm=="carry":
                target = (independent(b)[...,None,:]@T)[...,0,:]
            compare(target,tr[4][0],2e-6,0)
        if arm in ("read","both"):
            compare(tr[3][1],independent(b),2e-6,0)
    print("PASS R99-D transition reconstruction, path isolation, suffix, Metal/reference",flush=True)


def entropy(b):
    return -(b*np.log2(np.maximum(b,1e-100))).sum(-1)


def marg(b):
    return np.stack([b[...,2]+b[...,3],b[...,1]+b[...,3]],-1)


def product(b):
    x,y = np.moveaxis(marg(b),-1,0)
    return np.stack([(1-x)*(1-y),(1-x)*y,x*(1-y),x*y],-1)


def mi(b):
    return entropy(product(b))-entropy(b)


def tv(b):
    return .5*np.abs(b).sum(-1)


def diagnostics(b,T):
    # All statistics are per token, conditional on the recorded kernel.
    b = b/b.sum(-1,keepdims=True)
    T = T/T.sum(-1,keepdims=True)
    out = (b[...,None,:]@T)[...,0,:]
    diff = ((b-product(b))[...,None,:]@T)[...,0,:]
    direction = np.array([.5,-.5,-.5,.5])@T
    print("MI in/out",mi(b).mean(),mi(out).mean(),"entropy in/out",entropy(b).mean(),entropy(out).mean(),
          "max mass",out.max(-1).mean(),"input-output MI", (entropy(out)-(b*entropy(T)).sum(-1)).mean(),
          "Dobrushin",tv(T[...,None,:,:]-T[...,:,None,:]).max((-1,-2)).mean(),
          "checker TV",tv(direction).mean(),"corr TV in/out",tv(b-product(b)).mean(),tv(diff).mean(),
          "mean absolute marginal change",np.abs(marg(diff)).reshape(-1,2).mean(0))
    codes,n = np.unique(T.argmax(-1).reshape(-1,4),axis=0,return_counts=True)
    print("dominant row destinations",[(codes[i].tolist(),int(n[i])) for i in n.argsort()[::-1][:4]],
          "out marginal entropies",entropy(np.stack([marg(out),1-marg(out)],-1)).reshape(-1,2).mean(0),
          "out mean mass",out.reshape(-1,4).mean(0))
    return out


def main(data,sha):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    path = data/"r98full/exits.npz"
    assert digest(path)==sha
    p = mx.load(str(path))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in model().params.items()}
    arms = ("base","read","carry","both","last","skip")
    verify(p,arms)
    val,lengths = validation(data)
    states = []
    for arm in arms:
        bits,changes = [],[]
        for batch in val.split(32):
            x,_,y = shifted(batch)
            rec = []
            pred = read(p,x,arm,record=rec if arm in ("base","read") else None)
            bits.append(np.asarray(-mx.log2(mx.take_along_axis(pred,y.T[...,None],-1)[...,0])))
            if rec:
                b,T,h = (mx.stack(v,0) for v in zip(*rec))
                if arm=="base":
                    states.append((np.asarray(b),np.asarray(T)))
                else:
                    _,_,h0 = zip(*base_rec(p,x))
                    norm = lambda a: a*mx.rsqrt(mx.mean(a*a,-1,keepdims=True)+1e-6)
                    changes.append(np.asarray(mx.sqrt(mx.mean((norm(h[3::4])-norm(mx.stack(h0)[3::4]))**2,-1))))
        bits = np.concatenate(bits).astype(float)
        assert np.isfinite(bits).all()
        print(arm,"BPB",bits.sum()/262007,flush=True)
        if arm=="base":
            ref = bits
            assert abs(bits.sum()/262007-2.136146)<2e-6
            b,T = (np.concatenate(v,axis=1).astype(float) for v in zip(*states))
            b,T = b.reshape(4,4,-1,4),T.reshape(4,4,-1,4,4)
            for i in range(4):
                out = diagnostics(b[:,i],T[:,i])
            for j in (2,3):
                for k in (2,3):
                    print("swap b,T",j,k,mi((b[:,j,...,None,:]@T[:,k])[...,0,:]).mean())
            print("fraction MI decreases",np.mean(mi(out)<mi(b[:,3])),flush=True)
            del states,b,T
        else:
            report(bits-ref,lengths)
            if changes:
                print("read normalized h RMS",np.concatenate(changes,axis=1).mean())


def base_rec(p,x):
    rec = []
    forward(p,x,transitions=rec)
    return rec


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
