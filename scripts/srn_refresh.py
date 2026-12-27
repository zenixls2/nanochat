"""Guarded R74: weighted frozen diagnostics and equal-data BP timings."""
import sys
import time
from pathlib import Path
import mlx.core as mx
import torch
from nanochat.srn_backprop import CompiledAdam, packed_inputs, export
from nanochat.srn_vector import Vector
from scripts.srn_backprop_train import preflight,fast_check,compare,make,prepare,digest,score


class Refresh(Vector):
    def reset(self,tol):
        self.tol = tol
        self.hist = torch.zeros(17,dtype=torch.int64)

    def reads(self,x):
        prod = torch.eye(16)
        stop = torch.zeros_like(x.T)
        last = None
        for d,(p,_,_) in enumerate(self.layers(x,torch,16),1):
            if last is not None:
                small = .5*(p-last).abs().sum(-1).amax(-1)<=self.tol
                stop = torch.where((stop==0)&small,d,stop)
                p = torch.where(((stop>0)&(stop<d))[...,None,None],last,p)
            last = p
            prod = prod@p
            if (stop>0).all():
                prod = prod@torch.linalg.matrix_power(p,16-d)
                break
        self.hist += torch.bincount(torch.where(stop==0,16,stop).flatten(),minlength=17)
        return prod.transpose(0,1)


def checks(m):
    y = torch.randint(1015,(4,64),generator=torch.Generator().manual_seed(74))
    for tol in (-1.,.001,1.):
        m.reset(tol)
        p = m.predict(y)
        altered = y.clone()
        altered[:,23:] = 5
        torch.testing.assert_close(m.predict(altered)[:,:23],p[:,:23])
        if tol==-1:
            ref = make(False)
            ref.load_state_dict(m.state_dict())
            torch.testing.assert_close(ref.predict(y),p)
        if tol==1:
            a,b = [k for k,_,_ in m.layers(y,torch,2)]
            torch.testing.assert_close(m.reads(y),(a@torch.linalg.matrix_power(b,15)).transpose(0,1))
    base = make(False)
    batch = packed_inputs(base,y)
    opts = {k:CompiledAdam(base,k) for k in ("full","tree","cap","repeat","factored")}
    for opt in opts.values():
        a = opt.params["accept"]
        opt.params["accept"] = .6*mx.sin(mx.arange(a.size).reshape(a.shape))
    for d in (0,2,7,16):
        for left,right in (("full","tree"),("full","factored"),("cap","repeat" if d>2 else "full")):
            def grad(opt):
                return opt.grad(opt.params,*batch,d)
            a,g = grad(opts[left])
            b,h = grad(opts[right])
            compare(a,b,2e-5,0)
            for k in g:
                compare(g[k],h[k],3e-7,1e-3)
    print("PASS causal adaptive, full/cap replay, ordered tree and shared power gradients",flush=True)


def rank(x):
    x = x.flatten(0,-2).double()
    x -= x.mean(0)
    w = torch.linalg.eigvalsh(x.T@x).flip(0).clamp_min(0)
    w /= w.sum()
    return (round(float(torch.exp(-torch.special.xlogy(w,w).sum())),3),
            int((w.cumsum(0)<.99).sum()+1))


def audit(m,val):
    x = val[:32].roll(1,1)
    x[:,0] = 1015
    for d,(_,h,aux) in enumerate(m.layers(x,torch,16),1):
        if d in (1,4,8,16):
            q,_,key,v = aux[:4]
            print("rank",d,"h/q/key/value",*(rank(t) for t in (h,q,key,v)),flush=True)
    for tol in (-1.,.0001,.001,1.):
        m.reset(tol)
        t = time.monotonic()
        bpb = score(m,val)["bpb"]
        if tol==-1:
            assert abs(bpb-2.6198334987450917)<1e-6
        print("frozen",tol,bpb,"mean",float((m.hist*torch.arange(17)).sum()/val.numel()),
              "hist",m.hist.tolist(),"seconds",time.monotonic()-t,flush=True)


def bench(cache,val):
    y = torch.from_file(str(cache),size=320*2048,dtype=torch.uint16).long().view(-1,32,64)
    assert y.max()<1015
    ds = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58)).tolist()
    for mode in ("full","tree","factored","cap"):
        m = make(False)
        opt = CompiledAdam(m,mode)
        mx.reset_peak_memory()
        t = time.monotonic()
        for i,row in enumerate(y,1):
            nll = opt.step(packed_inputs(m,row),ds[i-1],i)
            if i==64:
                warm = time.monotonic()
        end = time.monotonic()
        export(m,opt.params)
        print("BP",mode,"cold",end-t,"warm tok/s",256*2048/(end-warm),
              "peak",mx.get_peak_memory(),"last",nll,"full16 bpb",score(m,val)["bpb"],flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    preflight(False)
    fast_check()
    path = data/"r73fast/final.pt"
    assert digest(path)=="79ca09330ef208935ade2f575ba8b637d0d86a8fb5f39c9c524dd4aef63a8470"
    m = Refresh(32)
    m.load_state_dict(torch.load(path,weights_only=True))
    checks(m)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    if out.name=="r74rank":
        audit(m,val)
    else:
        assert out.name=="r74bench"
        bench(cache,val)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
