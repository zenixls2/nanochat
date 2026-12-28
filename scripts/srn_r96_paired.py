"""Paired block uncertainty and a frozen R95 history intervention."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import mlx.core as mx
from scripts.srn_climb import VAL,documents,restore,digest
from scripts.srn_r96 import check,model,probabilities,shifted,compare
from scripts.srn_r93_control import control
from nanochat.srn_fusion import predict


def validation(data):
    bpe = data/"r95full/bpe.json"
    source = data/"climbmix_06542.parquet"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert digest(source)==VAL
    texts,n = [],0
    for s in documents(source):
        texts.append(s)
        n += len(s)
        if n>=300000:
            break
    tok = restore(bpe)
    raw = "\n".join(texts)
    seq = tok.encode(raw)
    assert tok.decode(seq)==raw and max(seq)<1015
    lengths = np.array([len(bytes.fromhex(t)) for t in json.loads(bpe.read_text())])[seq]
    count = int((lengths.cumsum()<=262144).sum())//64*64
    assert count==103680 and lengths[:count].sum()==262007
    return torch.tensor(seq[:count]).view(-1,64),lengths[:count].reshape(-1,64)


def measure(p,arm,val):
    def distribution(x):
        return predict(p,x) if arm=="last" else probabilities(p,x,arm,4)
    x,_,y = shifted(val[:3])
    prob = distribution(x)
    compare(prob.sum(-1),mx.ones((3,64)),4e-6,0)
    for cut in (15,32,49):
        alt = mx.concatenate([x[:cut],(x[cut:]+17)%1015])
        compare(prob[:,:cut],distribution(alt)[:,:cut],5e-6,0)
    @mx.compile
    def score(x,y):
        return -mx.log2(mx.take_along_axis(distribution(x),y.T[...,None],-1)[...,0])
    compare(score(x,y),-mx.log2(mx.take_along_axis(prob,y.T[...,None],-1)[...,0]),5e-5,1e-5)
    bits = np.concatenate([np.asarray(score(x,y)) for x,_,y in map(shifted,val.split(16))])
    assert np.isfinite(bits).all()
    return bits.astype(np.float64)


def report(delta,lengths):
    # 1620 adjacent windows, 45 blocks of 36. Preserve the byte denominator.
    sums = delta.reshape(45,-1).sum(1)
    sizes = lengths.reshape(45,-1).sum(1)
    ids = np.random.default_rng(96).integers(45,size=(10000,45))
    sampled = sums[ids].sum(1)/sizes[ids].sum(1)
    by_pos = delta.reshape(-1,4,16).sum((0,2))/lengths.reshape(-1,4,16).sum((0,2))
    print("delta",delta.sum()/lengths.sum(),"95%",np.quantile(sampled,[.025,.975]),
          "blocks improved",int((sums<0).sum()),"by position",by_pos,flush=True)


def main(data,*pins):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    for arm in ("prefix","lt","thin"):
        check(arm)
    val,lengths = validation(data)
    results = {}
    for arm,sha in zip(("last","prefix","lt","thin"),pins,strict=True):
        path = data/("r95full" if arm=="last" else "r96"+arm)/"exits.npz"
        assert digest(path)==sha
        p = mx.load(str(path))
        template = control() if arm=="last" else model(arm)
        assert p.keys()==template.params.keys()
        assert all(t.shape==template.params[k].shape and t.dtype==mx.float32 for k,t in p.items())
        results[arm] = measure(p,arm,val)
        print(arm,"BPB",results[arm].sum()/lengths.sum(),flush=True)
        if arm=="last":
            assert abs(results[arm].sum()/lengths.sum()-2.10833955)<2e-6
            results["intervention"] = measure(p,"prefix",val)
            # Before the first boundary, both read precisely the same history.
            assert np.max(np.abs(results["last"][:,:16]-results["intervention"][:,:16]))<.002
        mx.clear_cache()
    for a,b in (("intervention","last"),("prefix","last"),("lt","last"),("thin","last"),
                ("prefix","lt"),("thin","prefix")):
        print(a,"minus",b)
        report(results[a]-results[b],lengths)


if __name__=="__main__":
    main(Path(sys.argv[1]),*sys.argv[2:])
