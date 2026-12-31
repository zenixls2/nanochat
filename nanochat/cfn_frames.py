"""Fixed, scaled tight frames for the R146 projection budget exchange."""
from functools import lru_cache
import numpy as np
import mlx.core as mx


@lru_cache(maxsize=1)
def frames():
    gen=np.random.Generator(np.random.PCG64(146))
    i=np.arange(96)
    dct=np.cos(np.pi/96*i[:,None]*(i+.5))*np.sqrt(2/96)
    dct[0]/=np.sqrt(2)
    def block():
        left,right=gen.permutation(96),gen.permutation(96)
        signs=gen.choice([-1,1],size=(2,96))
        return signs[0,:,None]*dct[left][:,right]*signs[1]
    # R140 expanded entries have variance .28²/(8*48).
    return tuple(.14*np.vstack([block() for _ in range(4)]) for _ in range(4))


def masks(mode):
    head,chosen=np.unpackbits(np.frombuffer(mode,np.uint8)).reshape(2,1024).astype(bool)
    assert head.sum()==224 and chosen.sum()==192 and not (chosen&~head).any()
    return head,chosen


def untie(p,mode):
    head,chosen=masks(mode)
    for s in "0123":
        del p["down"+s]
    p["emit"]=p["head"][mx.array(np.flatnonzero(chosen[head]).astype("i"))]
    return p


def decoder(table,emit,mode):
    _,chosen=masks(mode)
    other=np.flatnonzero(~chosen).astype("i")
    order=np.argsort(np.r_[np.flatnonzero(chosen),other]).astype("i")
    return mx.concatenate([emit,table[mx.array(other)]])[mx.array(order)]


def check_frames(p,z,mode,expand):
    _,chosen=masks(mode)
    assert "emit" in p and not any(k.startswith("down") for k in p)
    np.testing.assert_array_equal(np.asarray(z["decoder"]),np.asarray(z["E"]))
    for s in "0123":
        b=np.asarray(z["down"+s],float)
        for piece in np.split(b,4):
            np.testing.assert_allclose(piece.T@piece,.14**2*np.eye(96),atol=1e-8)
    zero=expand(dict(p,emit=mx.zeros_like(p["emit"])),mode)
    assert mx.array_equal(zero["E"],z["E"]).item()
    assert not np.asarray(zero["decoder"])[chosen].any()
    assert np.array_equal(np.asarray(zero["decoder"])[~chosen],np.asarray(z["E"])[~chosen])
    def selected(w):
        return expand(w,mode)["decoder"][mx.array(np.flatnonzero(chosen).astype("i"))].sum()
    grad=mx.grad(selected)(p)
    assert mx.all(grad["emit"]==1).item() and mx.all(grad["head"]==0).item()
    print("PASS R146 scaled frames and independent selected output rows",flush=True)
