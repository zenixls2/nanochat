"""Lossless shared archive for two R104 endpoints; no training or evaluation data."""
from pathlib import Path
import sys
import numpy as np
import hashlib
import lzma
from nanochat.cfn_pack import pack,planes,unplanes
from scripts.cfn_r104 import initial,check
from scripts.srn_r93_control import digest


def unpack(path,shapes):
    payload=path.read_bytes()
    assert payload[:4]==b"CFP1" and hashlib.sha256(payload[36:]).digest()==payload[4:36]
    buf=lzma.decompress(payload[36:])
    a,b={},{}
    for k,shape in sorted(shapes.items()):
        n=int(np.prod(shape))
        x=unplanes(buf[:4*n],n,32)
        delta=unplanes(buf[4*n:8*n],n,32)
        buf=buf[8*n:]
        a[k]=x.view("f").reshape(shape)
        b[k]=(x^delta).view("f").reshape(shape)
    assert not buf
    return a,b


def main(root,out):
    check()
    paths=root/"r104full/exits.npz",root/"r104joint/joint.npz"
    assert digest(paths[0])=="379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8"
    assert digest(paths[1])=="79ee3a813746af223c76c075c60c40e4ec8d57b7660486c812c1f812ee87e3db"
    shapes={k:v.shape for k,v in initial().items()}
    with np.load(paths[0],allow_pickle=False) as f,np.load(paths[1],allow_pickle=False) as g:
        a,b=dict(f),dict(g)
    for w in (a,b):
        assert {k:v.shape for k,v in w.items()}==shapes
        assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in w.values())
    # XOR patterns are arbitrary unsigned words, including float NaN encodings.
    chunks=[]
    for k in sorted(shapes):
        x,y=a[k].view("I").ravel(),b[k].view("I").ravel()
        chunks.extend([planes(x,32),planes(x^y,32)])
    body=lzma.compress(b"".join(chunks),preset=3)
    payload=b"CFP1"+hashlib.sha256(body).digest()+body
    out.mkdir(exist_ok=True)
    path=out/"pair.cfn"
    if not path.exists():
        path.write_bytes(payload)
    assert path.read_bytes()==payload
    for orig,decoded in zip((a,b),unpack(path,shapes),strict=True):
        assert all(v.tobytes()==decoded[k].tobytes() for k,v in orig.items())
    print("PASS bitwise equality both checkpoints; raw",sum(p.stat().st_size for p in paths),
          "independent",len(pack(a,32))+len(pack(b,32)),"joint",len(payload),"SHA",digest(path))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
