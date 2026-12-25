"""Frozen R61 interventions; ablations are diagnostics, never trained scores."""
import json
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
from scripts.srn_precision_train import evaluate
from scripts.srn_climb import documents, digest, VAL
from scripts.srn_bpe import restore
from scripts.srn_precision_checks import check
from nanochat.srn_precision import Precision


def main(data):
    check()
    mx.set_cache_limit(48<<20)
    root = data/"r61climb"
    shard = data/"climbmix_06542.parquet"
    assert digest(shard)==VAL
    assert digest(root/"latest.npz")=="81f91385714cda22510063d57a18c49e73118efa2d05b5cedfbcf84ff32ab39f"
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    tok = restore(root/"bpe.json")
    texts,chars = [],0
    for doc in documents(shard):
        texts.append(doc)
        chars += len(doc)
        if chars>=300000:
            break
    raw = "\n".join(texts)
    ids = tok.encode(raw)[:103680]
    lens = [len(bytes.fromhex(s)) for s in json.loads((root/"bpe.json").read_text())]
    assert max(ids)<1015 and sum(lens[i] for i in ids)==262007
    val = np.asarray(ids,dtype=np.int32).reshape(-1,64)
    with np.load(root/"latest.npz",allow_pickle=False) as ckpt:
        for mode in ("trained","one","reset","flat-B0","flat-B1","flat-both","flat-gates"):
            m = Precision(rho=1. if mode=="one" else .5)
            for k in ("pi","a","b","g"):
                setattr(m,k,mx.array(ckpt[k]))
            if mode=="reset":
                m.a = mx.broadcast_to(m.pi[:,None,:],m.a.shape)
            if mode in ("flat-B0","flat-B1","flat-both"):
                m.b = mx.stack([mx.ones_like(b) if mode in ("flat-both",f"flat-B{i}") else b
                                for i,b in enumerate(m.b)])
            if mode=="flat-gates":
                m.g = mx.ones_like(m.g)
            score = evaluate(m,val)
            if mode=="trained":
                assert abs(score-3.089545234923418)<1e-6
                for a in ckpt["a"]:
                    print("max row TV",.5*abs(a[:,None]-a[None]).sum(-1).max())
            print(mode,score,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
