"""Fixed R122 run on the WikiText-103 raw training stream, or frozen audit."""
from pathlib import Path
import sys
import time
import math
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
import torch
from scripts.cfn107_audit import cfn,load
from scripts.srn_r93_control import blocks,digest,schedule
from scripts.srn_bpe import restore

TRAIN=("74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
       "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720")
VAL="204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
COUNT=48000*2048


def tokens(path,tok):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=["text"],use_threads=False):
        text="".join(batch.column(0).to_pylist())
        ids=tok.encode(text)
        assert tok.decode(ids)==text
        if ids:
            assert min(ids)>=0 and max(ids)<1015
            yield np.array(ids,dtype="<u2")


def train(data,tok,cfg):
    paths=[data/f"wt103raw{i}.parquet" for i in range(2)]
    assert tuple(map(digest,paths))==TRAIN and VAL not in TRAIN
    out=data/"r122wiki"
    out.mkdir()
    cache=out/"train.u16"
    n=0
    with cache.open("xb") as f:
        for path in paths:
            for ids in tokens(path,tok):
                part=ids[:COUNT-n]
                f.write(part.tobytes())
                n+=len(part)
                if n==COUNT:
                    break
            print("train stream",path.name,n,flush=True)
            if n==COUNT:
                break
    assert n==COUNT and cache.stat().st_size==2*COUNT
    pin=digest(cache)
    print("PASS training-only WikiText raw replay",n,pin,flush=True)
    net=cfn.Grouped(*cfg)
    assert sum(a.size for a in net.params.values())==122144
    step=net.build(4)
    start=time.monotonic()
    pending=[]
    for i,(x,ds,y) in enumerate(blocks(cache,0,48000,torch.Generator().manual_seed(107)),1):
        if i==1:
            assert (np.asarray(x[0])==1015).all() and np.array_equal(np.asarray(x[1:]),np.asarray(y[:-1]))
            assert np.array_equal(np.asarray(y.T).ravel(),np.fromfile(cache,"<u2",2048))
        l,net.params,net.m,net.v=step(net.params,net.m,net.v,x,ds,y,
            mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,net.params,net.m,net.v)
        pending.append(l)
        if len(pending)>1:
            assert math.isfinite(pending.pop(0).item())
        if i%4000==0:
            mx.eval(net.params,net.m,net.v)
            print(i,"train NLL",l.item(),"elapsed",time.monotonic()-start,flush=True)
    assert i==48000 and math.isfinite(l.item()) and digest(cache)==pin
    path=out/"exits.npz"
    mx.savez(str(path),**net.params)
    print("fixed endpoint",digest(path),flush=True)


def audit(data,tok,cfg,pin,cachepin,*,epoch=False):
    from scripts.cfn_quality import run
    val=data/"wt103rawval.parquet"
    assert digest(val)==VAL and VAL not in TRAIN
    v=np.concatenate(list(tokens(val,tok))).astype("i")
    v=v[:len(v)//64*64]
    lengths=np.array([len(tok.decode_single_token_bytes(i)) for i in range(1015)])
    size=lengths[v].sum()
    rows=torch.tensor(v.reshape(-1,64),dtype=torch.long)
    print("WikiText validation tokens/bytes",len(v),size,flush=True)
    endpoints=(("r122","f9c08279ffbe5b9711448846d216c8dadc6af32be82baab891cd0fb97b4dc408"),
               ("r122wiki",pin))
    if epoch:
        assert (len(v),size)==(504448,1144167)
        endpoints=(("r122epoch",pin),)
    for name,key in endpoints:
        p=load(data,name,key,cfn.initial(cfg[0]))
        cfn.precision(p,cfn.shifted(rows[:4])[0],cfg[0])
        z=cfn.expand(p,cfg[0])
        @mx.compile
        def bits(x,y):
            prob=cfn.predict(z,x)
            return -mx.log2(mx.take_along_axis(prob,y.T[...,None],-1)).sum()
        total=sum(bits(x,y).item() for x,_,y in map(cfn.shifted,rows.split(32)))
        assert math.isfinite(total)
        print(name,"WikiText BPB",total/size,flush=True)
        run(z,tok)
        run(z,tok,("capital of France is","Capital of France is","the capital of France is",
                   "The capital city of France is","France 's capital is","France's capital is"))
    if epoch:
        from scripts.cfn_wiki_coverage import score
        for s in (" Paris","The capital of France is Paris"):
            ids=tok.encode(s)
            pieces=[tok.decode_single_token_bytes(i) for i in ids]
            assert b"".join(pieces)==s.encode()
            print(repr(s),ids,pieces)
        for country in ("France","Italy","Japan"):
            print(country,"P( Paris)",score(z,tok,"The capital of "+country+" is","Paris"))
        return
    # Descriptive coverage only, after all generations. No input to optimization.
    cache=data/"r122wiki/train.u16"
    assert digest(cache)==cachepin and cache.stat().st_size==2*COUNT
    counts=np.zeros(6,dtype=int)
    with cache.open("rb") as f:
        for chunk in iter(lambda:f.read(2*64*2048),b""):
            for row in np.frombuffer(chunk,"<u2").reshape(-1,64):
                s=tok.decode(row.tolist()).lower()
                counts+=[int(all(w in s for w in words)) for words in (
                    ("france",),("paris",),("france","paris"),("france","paris","capital"),
                    ("capital of france",),("capital of france is paris",))]
    print("64-token windows with substrings France, Paris, both, both+capital, phrase, full:",counts)


if __name__=="__main__":
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    data=Path(sys.argv[1])
    bpe=data/"r104full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    cfg=cfn.config("r122")
    cfn.check(*cfg)
    if len(sys.argv)==2:
        train(data,restore(bpe),cfg)
    elif len(sys.argv)==3:
        audit(data,restore(bpe),cfg,sys.argv[2],None,epoch=True)
    else:
        audit(data,restore(bpe),cfg,*sys.argv[2:])
