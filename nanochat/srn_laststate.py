"""R100-D: forward-local R98 LastKV cache. Only committed chunks persist."""
import mlx.core as mx
from .srn_jointkv import norm, rotate, split


def pack(h,b):
    assert h.dtype==b.dtype==mx.float32 and h.shape[-1]==32
    assert b.shape==(*h.shape[:-1],4)
    return mx.concatenate([h,b],-1)


def unpack(c):
    assert c.dtype==mx.float32 and c.shape[-1]==36
    return c[...,:32],c[...,32:]


def replay(p,t,c):
    h,b = unpack(c)
    r = norm(h)*p["gain2"]
    _,k,v = mx.split(r@p["memory2"],3,-1)
    return rotate(split(k),t),split(v),b


class LastState:
    def __init__(self,kind,verify=None):
        assert kind in ("decoder","direct","sidecar")
        self.kind,self.verify = kind,verify
        self.chunks = []

    def commit(self,p,t,h,b,k,v):
        assert t==16*len(self.chunks) and h.shape[1]==16
        if self.kind=="sidecar":
            self.chunks.append((k,v,b))
        else:
            c = pack(h,b)
            if self.verify is not None:
                self.verify(p,t,c,h,b,k,v)
            self.chunks.append(c)

    def restore(self,p,t):
        assert t==16*len(self.chunks)
        if not t:
            return None,None
        rows = self.chunks if self.kind=="sidecar" else [
            replay(p,j*16,c) for j,c in enumerate(self.chunks)]
        k,v,b = zip(*rows)
        history = mx.concatenate(k,2),mx.concatenate(v,2)
        return history,None if self.kind=="decoder" else mx.concatenate(b,1)
