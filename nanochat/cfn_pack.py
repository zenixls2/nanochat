"""R104 weight storage only. Restore float32 before running the original model."""
import hashlib
import lzma
from pathlib import Path
import numpy as np


def planes(x, width):
    bits = (x[:, None] >> np.arange(width, dtype=np.uint32)) & 1
    return np.packbits(bits.T).tobytes()


def unplanes(buf, n, width):
    bits = np.unpackbits(np.frombuffer(buf, np.uint8)).reshape(width, n)
    return np.bitwise_or.reduce(bits.astype(np.uint32) <<
                                np.arange(width, dtype=np.uint32)[:, None], axis=0)


def pack(weights, width):
    """Canonical sorted R104 tensor order, little endian. No prediction data."""
    chunks = []
    for name in sorted(weights):
        x = np.asarray(weights[name], dtype="<f4").ravel()
        assert x.size % 8 == 0 and np.isfinite(x).all()
        if width == 32 or x.size < 1024:
            chunks.append(planes(x.view("<u4"), 32))
        elif width == 16:
            chunks.append(planes(x.astype("<f2").view("<u2"), 16))
        else:
            limit = 2**(width-1)-1
            groups = x.reshape(-1, 128)
            scale = np.maximum(np.abs(groups).max(1)/limit, 2**-24).astype("<f2")
            codes = np.rint(groups/scale.astype("f")[:, None]).clip(-limit, limit)
            chunks.extend([scale.tobytes(), planes((codes+limit).astype("I").ravel(), width)])
    raw = b"".join(chunks)
    zipped = lzma.compress(raw, preset=3)
    body = b"CFN1"+bytes([width, int(len(zipped)<len(raw))])+min((raw,zipped),key=len)
    return hashlib.sha256(body).digest()+body


def restore(path, shapes):
    """Decode with the architecture shapes only; no reference weights required."""
    data = Path(path).read_bytes()
    body = data[32:]
    if hashlib.sha256(body).digest()!=data[:32] or body[:4]!=b"CFN1":
        raise ValueError("damaged CFN archive")
    width, compressed = body[4:6]
    if width not in (32,16,8,7,6) or compressed not in (0,1):
        raise ValueError("unknown format")
    buf = memoryview(lzma.decompress(body[6:]) if compressed else body[6:])
    def take(n):
        nonlocal buf
        block, buf = buf[:n], buf[n:]
        return block
    weights = {}
    for name, shape in sorted(shapes.items()):
        n = int(np.prod(shape))
        if width == 32 or n < 1024:
            x = unplanes(take(n*4), n, 32).view("f")
        elif width == 16:
            x = unplanes(take(n*2), n, 16).astype("<u2").view("<f2").astype("f")
        else:
            scale = np.frombuffer(take(n//64), "<f2").astype("f")
            q = unplanes(take(n*width//8), n, width).astype("f")-(2**(width-1)-1)
            x = q.reshape(-1,128)*scale[:,None]
        if not np.isfinite(x).all():
            raise ValueError(name)
        weights[name] = x.reshape(shape)
    if len(buf):
        raise ValueError("extra bytes")
    return weights
