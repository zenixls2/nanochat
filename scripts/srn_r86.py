"""Frozen routing certificate. Only calibration may change the remap."""
from pathlib import Path
import sys
import numpy as np
import torch
import mlx.core as mx
from scripts.srn_r85 import verify,forward,shifted,exit_lp,predict
from scripts.srn_r83 import data_for,digest

SHA = "1b58e4359d81df53eb139c30e5a3eba350491e133137b0fc0d7486595dced259"
BASE = .05+.80*np.eye(4)


def frozen(p,x,y):
    a,l = [],[]
    for t,pi,r,z in forward(p,x,mx.full((4,x.shape[1]),4)):
        a.append(pi)
        l.append(exit_lp(r,z,y[t:t+16]))
    return tuple(mx.concatenate(v,-1).reshape(4,-1).T for v in (a,l))


def inputs(prior,lp):
    # Invert the known floor, guarding FP32 subtraction at zero.
    raw = np.maximum((np.array(prior,dtype=np.float64)-.05)/.8,0.)
    raw /= raw.sum(1,keepdims=True)
    np.testing.assert_allclose(raw@BASE,np.array(prior),atol=3e-7)
    log = np.array(lp,dtype=np.float64)
    shift = log.max(1,keepdims=True)
    return raw,np.exp(log-shift),shift.mean()


def value(r,a,l,shift):
    prob = ((a@r)*l).sum(1)
    g = a.T@(l/prob[:,None])/len(a)
    return np.log(prob).mean()+shift,g


def gap(r,g,e):
    return e*g.sum()+(1-4*e)*g.max(1).sum()-(r*g).sum()


def calibrate(train):
    # Deterministic Frank-Wolfe, step by bounded derivative bisection.
    r = BASE.copy()
    a,l,_ = train
    for _ in range(60):
        _,g = value(r,*train)
        if gap(r,g,.05)<1e-8:
            break
        direction = BASE[g.argmax(1)]-r
        ratio = ((a@direction)*l).sum(1)/((a@r)*l).sum(1)
        lo,hi = 0.,1.
        for _ in range(16):
            mid = (lo+hi)/2
            if (ratio/(1+mid*ratio)).mean()>0:
                lo = mid
            else:
                hi = mid
        r += lo*direction
    assert r.min()>=.05-1e-12 and value(r,*train)[0]>=value(BASE,*train)[0]-1e-10
    np.testing.assert_allclose(r.sum(1),1,atol=1e-12)
    return r


def checks(p,f):
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(86)))
    pi,lp = f(x,y)
    np.testing.assert_array_equal(np.array(pi),np.array(f(x,(y+1)%1015)[0]))
    data = inputs(pi,lp)
    prob = np.array(predict(p,x))
    gold = np.take_along_axis(prob,np.array(y.T)[...,None],axis=-1)
    np.testing.assert_allclose(value(BASE,*data)[0],np.log(gold).mean(),atol=2e-5)
    r = calibrate(data)
    for e in (0.,.05):
        v,g = value(r,*data)
        u = e+(1-4*e)*np.eye(4)[g.argmax(1)]
        h = 1e-6
        dv = (value(r+h*(u-r),*data)[0]-v)/h
        np.testing.assert_allclose(dv,gap(r,g,e),atol=2e-5)
        assert value((r+u)*.5,*data)[0]-v<=.5*gap(r,g,e)+1e-10
    print("PASS R86 target intervention, independent likelihood, stochastic map, tangent derivative",flush=True)


def main(data,out):
    mx.set_cache_limit(64<<20)
    torch.set_num_threads(4)
    verify()
    path = data/"r85full"/"exits.npz"
    assert digest(path)==SHA
    p = mx.load(str(path))
    f = mx.compile(lambda x,y:frozen(p,x,y))
    checks(p,f)
    cache,val = data_for(data,out)
    def collect(rows):
        a,l = [],[]
        for batch in rows:
            x,_,y = shifted(batch)
            u,v = f(x,y)
            a.append(np.array(u))
            l.append(np.array(v))
        return inputs(np.concatenate(a),np.concatenate(l))
    with cache.open("rb") as stream:
        stream.seek(48000*2048*2)
        ids = np.fromfile(stream,"<u2",397*2048).astype("int64")
    assert len(ids)==397*2048 and ids.max()<1015
    cache.unlink()
    cal = collect(torch.from_numpy(ids).reshape(-1,64).split(32))
    r = calibrate(cal)
    print("calibration",len(cal[0]),"map",r,flush=True)
    np.save(out/"map.npy",r,allow_pickle=False)
    r = np.load(out/"map.npy",allow_pickle=False)
    r.setflags(write=False)
    test = collect(val.split(32))
    k = len(test[0])/(262007*np.log(2))
    assert abs(-value(BASE,*test)[0]*k-2.11545423)<3e-6
    for name,u in (("R85",BASE),("calibrated",r)):
        v,g = value(u,*test)
        print(name,"BPB",-v*k,"floor .05 / 0 BPB lower bounds",
              [(-v-gap(u,g,e))*k for e in (.05,0.)],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
