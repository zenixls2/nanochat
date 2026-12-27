"""R89 frozen shortcut, same graph fine-tuning controls as R88."""
import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.srn_r89 import verify,forward,shifted
from scripts.srn_r88_pairs import main,digest
from scripts.srn_climb import VAL,documents
from scripts.srn_bpe import restore
import torch


def logp(p,x,mode):
    ds = mx.full((4,x.shape[1]),4)
    return mx.concatenate([(r[...,None]*mx.softmax(z,-1)).sum(-2)
                           for _,r,z,_ in forward(p,x,ds,mode=mode)],1)


def run(data,out):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(2)
    verify()
    ck = data/"r89full"/"exits.npz"
    bpe = ck.with_name("bpe.json")
    sha = "eb67131ff1741c3a3cf37f45a3dd86249f97d708b5badc339e4c91691eaef584"
    assert digest(ck)==sha and digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p = mx.load(str(ck))
    f = mx.compile(lambda x:logp(p,x,"both"))
    g = mx.compile(lambda x:logp(p,x,"fixed"))
    x = mx.array(np.random.default_rng(89).integers(1015,size=(64,16),dtype=np.int32))
    x = mx.concatenate([mx.full((1,16),1015),x[1:]])
    exact = dict(p,persistent=mx.array([80.]))
    np.testing.assert_allclose(np.array(g(x)),np.array(logp(exact,x,"both")),atol=3e-5)
    alt = mx.concatenate([x[:34],(x[34:]+1)%1015])
    np.testing.assert_allclose(np.array(g(alt)[:,:34]),np.array(g(x)[:,:34]),atol=3e-6)
    print("PASS fixed read limit and suffix",flush=True)
    tok = restore(bpe)
    val = data/"climbmix_06542.parquet"
    assert digest(val)==VAL
    texts = []
    total = 0
    for text in documents(val):
        texts.append(text)
        total += len(text)
        if total>=300000:
            break
    ids = tok.encode("\n".join(texts))[:103680]
    assert len(tok.decode(ids).encode())==262007
    times = [[],[]]
    hits = np.zeros(2)
    for j,b in enumerate(torch.tensor(ids).view(-1,64).split(16)):
        x,_,y = shifted(b)
        for i in ((0,1) if j%2 else (1,0)):
            start = time.perf_counter()
            prob = (f,g)[i](x)
            mx.eval(prob)
            if j>=4 and len(b)==16:
                times[i].append(time.perf_counter()-start)
            hits[i] -= mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).sum().item()
    bits = hits/(262007*np.log(2))
    assert abs(bits[0]-2.11119229)<3e-6
    print("both/fixed BPB",bits,"median ms 16x64",np.median(times,axis=1)*1000,flush=True)
    mx.clear_cache()
    main(data,out,sha,"r89full")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
