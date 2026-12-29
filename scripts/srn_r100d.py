"""R100-D: verify exact words and separate cache representation from readout."""
import sys
from pathlib import Path
import numpy as np
import torch
import mlx.core as mx
from scripts.srn_r98 import check,model,compare,shifted
from scripts.srn_r97 import digest
from scripts.srn_r96_paired import validation,report
from nanochat.srn_compat import forward
from nanochat.srn_laststate import LastState,pack,unpack,replay


def exact(a,b):
    a,b = np.asarray(a),np.asarray(b)
    assert a.dtype==b.dtype==np.float32
    np.testing.assert_array_equal(a.view("uint32"),b.view("uint32"))


def verify(p,t,c,h,b,k,v):
    mx.eval(c)
    assert c.nbytes==144*h.shape[0]*16
    for src,dst in zip((h,b,k,v),(*unpack(c),*replay(p,t,c)[:2]),strict=True):
        exact(src,dst)


def read(p,x,arm,verify_cache=False):
    state = None if arm=="base" else LastState(arm,verify if verify_cache else None)
    r,z = forward(p,x,cache_state=state)
    return (r[...,None]*mx.softmax(z,-1)).sum(-2)


def integrity(p,arms):
    check()
    h = mx.array([[-0.,1e-30,-1e20,1.]*8])
    b = mx.array([[1.,2.**-40,0.,2.**-60]])
    c = pack(h,b)
    exact(unpack(c)[0],h)
    exact(unpack(c)[1],b)
    x,_,_ = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(100)))
    base = read(p,x,"base")
    for arm in arms:
        pr = read(p,x,arm,True)
        exact(pr[:,:16],base[:,:16])
        compare(pr.sum(-1),mx.ones_like(pr[...,0]),5e-6,0)
        alt = read(dict(p,decoder=mx.zeros_like(p["decoder"])),x,arm)
        if arm in ("direct","sidecar"):
            exact(pr,alt)
        else:
            assert mx.abs(pr-alt).max().item()>1e-7
        for cut in (9,16,35,49):
            xx = mx.concatenate([x[:cut],(x[cut:]+1)%1015])
            compare(pr[:,:cut],read(p,xx,arm)[:,:cut],5e-6,0)
        exact(pr,read(p,x[:,mx.array([1,0,2])],arm)[mx.array([1,0,2])])
        exact(pr,base if arm in ("base","decoder") else read(p,x,"sidecar"))
    print("PASS R100-D state/KV words, decoder isolation, causal suffix, batch order, weighted replay",flush=True)


def main(data,sha):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    path = data/"r98full/exits.npz"
    assert digest(path)==sha
    p = mx.load(str(path))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in model().params.items()}
    arms = ("base","decoder","sidecar","direct")
    integrity(p,arms)
    val,lengths = validation(data)
    losses = []
    for batch in val.split(32):
        x,_,y = shifted(batch)
        rows = []
        for arm in arms:
            prob = read(p,x,arm,arm in ("decoder","direct"))
            if arm in ("base","sidecar"):
                ref = prob
            else:
                exact(ref,prob)
            rows.append(np.asarray(-mx.log2(mx.take_along_axis(prob,y.T[...,None],-1)[...,0])))
        losses.append(np.stack(rows))
    bits = np.concatenate(losses,1).astype(float)
    assert np.isfinite(bits).all()
    assert np.array_equal(bits[0,:,:16],bits[3,:,:16])
    bpb = bits.sum((1,2))/lengths.sum()
    assert abs(bpb[0]-2.136146)<2e-6
    print("all FP32 words matched, including full vocab outputs",dict(zip(arms,bpb.tolist())))
    report(bits[3]-bits[0],lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
