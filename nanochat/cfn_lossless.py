"""R212 FP32 storage. Preserve the sign and every mantissa bit verbatim."""
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import struct
import zlib
import numpy as np


def group(k):
    if k.startswith(("glu","down")):
        return "FFN"
    if k.startswith(("src","read","clock")):
        return "Field"
    if k.startswith("lag") or k=="near":
        return "Lag"
    return "other"


def encode(p):
    groups=[]
    payload=[]
    for tag in ("FFN","Field","Lag","other"):
        keys=sorted(k for k in p if group(k)==tag)
        layout=[(k,list(p[k].shape)) for k in keys]
        assert all(np.asarray(p[k]).dtype==np.float32 for k in keys)
        x=np.concatenate([np.asarray(p[k]).ravel() for k in keys]).view("<u4")
        # Lower 16 bits, upper 7 mantissa bits + sign, then coded exponent.
        high=((x>>16)&127)|((x>>24)&128)
        exponent=(x>>23).astype("u1")
        body=x.astype("<u2").tobytes()+high.astype("u1").tobytes()+zlib.compress(exponent,9)
        groups.append((tag,layout,len(body)))
        payload.append(body)
    header=json.dumps(groups,separators=(",",":")).encode()
    body=b"CFNL1"+struct.pack("<I",len(header))+header+b"".join(payload)
    return hashlib.sha256(body).digest()+body,groups


def decode(data):
    body=memoryview(data)[32:]
    if hashlib.sha256(body).digest()!=data[:32] or body[:5]!=b"CFNL1":
        raise ValueError("invalid CFNL1 checksum or format")
    pos=9+struct.unpack_from("<I",body,5)[0]
    groups=json.loads(bytes(body[9:pos]))
    p={}
    for tag,layout,size in groups:
        counts=[int(np.prod(shape)) for _,shape in layout]
        n=sum(counts)
        chunk=body[pos:pos+size]
        pos+=size
        if not 0<n<=785104 or len(chunk)!=size or size<=3*n:
            raise ValueError("invalid block")
        stream=zlib.decompressobj()
        raw=stream.decompress(chunk[3*n:],n+1)
        if len(raw)!=n or not stream.eof or stream.unused_data:
            raise ValueError("invalid exponent stream")
        # Little-endian IEEE-754 byte layout. All bit operations are integer.
        buf=np.empty((n,4),np.uint8)
        buf.view("<u2")[:,0]=np.frombuffer(chunk,"<u2",n)
        h=np.frombuffer(chunk,"u1",n,2*n)
        e=np.frombuffer(raw,"u1")
        buf[:,2]=(h&127)|(e<<7)
        buf[:,3]=(h&128)|(e>>1)
        words=buf.view("<f4").ravel()
        i=0
        for (k,shape),count in zip(layout,counts,strict=True):
            if k in p or group(k)!=tag:
                raise ValueError("invalid layout")
            p[k]=words[i:i+count].reshape(shape)
            i+=count
    if pos!=len(body):
        raise ValueError("invalid length")
    return p


def load(path):
    """Return inference-ready MLX weights, without the source NPZ."""
    import mlx.core as mx
    p=decode(Path(path).read_bytes())
    for k in ("decoder","out","other"):
        p[k]=np.concatenate([p[k],p.pop("extra_"+k)],axis=1)
    return {k:mx.array(v) for k,v in p.items()}


@lru_cache(maxsize=1)
def _advance():
    import mlx.core as mx
    from .cfn_wide import predict
    @mx.compile
    def advance(w,x,t):
        token=predict(w,x[:,None])[0,t].argmax().astype(mx.int32)
        return mx.where(mx.arange(64)==t+1,token,x)
    return advance


def greedy(weights,prefix,count):
    """Submit dependent steps without synchronizing at every generated token."""
    import mlx.core as mx
    if not prefix or count<0 or len(prefix)+count>64:
        raise ValueError("one 64-token context required")
    advance=_advance()
    x=mx.array(prefix+[0]*(64-len(prefix)),mx.int32)
    for i in range(len(prefix)-1,len(prefix)+count-1):
        x=advance(weights,x,mx.array(i))
        mx.async_eval(x)
    return x[:len(prefix)+count].tolist()
