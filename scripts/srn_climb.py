"""One ClimbMix shard: paired 123K R58/GPT learning curves on Mac."""
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
import torch
from nanochat.gpt import GPT,GPTConfig
from nanochat.srn_conditional import Conditional
from nanochat.srn_residual import Residual
from nanochat.tokenizer import RustBPETokenizer
from scripts.srn_adaptive import run,verify
from scripts.srn_bpe import restore
from scripts.srn_checks import check_causal
from scripts.srn_deep import check
from scripts.srn_mac import pair


TRAIN = "054ddbd98abf30d773c54de578fc9d579bafeb6c14e04e97bd36aa90e825bf9b"
VAL = "769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def documents(path):
    for batch in pq.ParquetFile(path).iter_batches(64,columns=["text"],use_threads=False):
        for text in batch.column(0).to_pylist():
            if text:
                yield text


def prepare(data,out):
    train,val = (data/f"climbmix_{i:05d}.parquet" for i in (0,6542))
    assert train.resolve()!=val.resolve() and digest(train)==TRAIN and digest(val)==VAL
    held,seen = [],set()
    total = 0
    for text in documents(val):
        held.append(text)
        seen.add(hashlib.sha256(text.strip().encode()).digest())
        total += len(text)
        if total>=300000:
            break
    def source():
        for text in documents(train):
            if hashlib.sha256(text.strip().encode()).digest() not in seen:
                yield text
    def sample():
        remaining = 8000000
        for text in source():
            piece = text[:min(10000,remaining)]
            yield piece
            remaining -= len(piece)
            if not remaining:
                break
    tok = RustBPETokenizer.train_from_iterator(sample(),1024)
    bos = tok.get_bos_token_id()
    assert bos==1015
    ranks = [tok.decode_single_token_bytes(i) for i in range(bos)]
    bpe = out/"bpe.json"
    bpe.write_text(json.dumps([b.hex() for b in ranks]))
    tok = restore(bpe)
    lens = torch.tensor(list(map(len,ranks)))
    raw = "\n".join(held)
    ids = torch.tensor(tok.encode(raw))
    assert tok.decode(ids.tolist())==raw and ids.max()<bos
    n = int((lens[ids].cumsum(0)<=262144).sum())//64*64
    assert n>=65536
    valid = ids[:n].view(-1,64)
    buf,docs,chars = [],0,0
    cache = out/"train.u16"
    with cache.open("wb") as f:
        def flush():
            for text,row in zip(buf,tok.encode(buf,num_threads=4),strict=True):
                assert tok.decode(row)==text and max(row)<bos
                f.write(np.asarray(row,dtype="<u2").tobytes())
            buf.clear()
        for text in source():
            buf.append(("\n" if docs else "")+text)
            docs += 1
            chars += len(text)+1
            if chars>=250000:
                flush()
                chars = 0
        if buf:
            flush()
    print("PASS split, token replay; docs",docs,"train tokens",cache.stat().st_size//2,
          "train SHA",digest(cache),"BPE SHA",digest(bpe),"validation tokens",n,
          "validation bytes",int(lens[valid].sum()),flush=True)
    return cache,valid,lens,bos


@torch.inference_mode()
def evaluate(m,g,val,bos,size):
    g.eval()
    scores = torch.zeros(3,dtype=torch.double)
    for y in val.split(16):
        x,_ = pair(y,bos)
        # All logits are computed before selecting the observed outcome.
        for i,p in enumerate((g(x).log_softmax(-1),run(m,x,16)[0].log(),run(m,x,None)[0].log())):
            assert torch.isfinite(p).all() and (p.logsumexp(-1).abs()<1e-4).all()
            scores[i] -= p.gather(2,y[...,None]).double().sum()
    g.train()
    return (scores/np.log(2)/size).tolist()


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    check(16,5)
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    torch.manual_seed(42)
    g = GPT(GPTConfig(sequence_len=64,vocab_size=1024,n_layer=2,n_embd=32,n_head=1,
                      n_kv_head=1,window_pattern="L"),pad_vocab_size_to=1)
    g.init_weights()
    m = Residual(1024,16,5,64,bos,tilt=True)
    m.running_loss = torch.zeros(4)
    assert sum(p.numel() for p in g.parameters())==122922
    assert sum(p.numel() for p in m.buffers())==122720
    assert not {p.data_ptr() for p in g.parameters()} & {p.data_ptr() for p in m.buffers()}
    from scripts.srn_horizon import DoubleResidual
    clone = DoubleResidual(1024,16,5,64,bos,tilt=True)
    clone.load_state_dict(m.state_dict())
    clone.double()
    for t in (clone.pi,clone.t,clone.s,clone.query,clone.key,clone.value):
        t.div_(t.sum(-1,keepdim=True))
    # Asymmetric fixture for both equilibrium and variable-depth filtering.
    clone.accept.copy_(torch.linspace(.2,.8,clone.accept.numel()).view_as(clone.accept))
    verify(clone)
    x,_ = pair(torch.arange(128).view(2,64),bos)
    check_causal(g,x)
    check_causal(m,x)
    with torch.no_grad():
        old = g.lm_head.weight.clone()
        assert g(x).abs().max()>0
        g.lm_head.weight.zero_()
        assert g(x).abs().max()==0
        g.lm_head.weight.copy_(old)
    print("PASS paired geometry, causal filters, GPT head intervention",flush=True)
    opt = torch.optim.AdamW(g.parameters(),lr=.004)
    count = cache.stat().st_size//2
    steps = count//2048
    depths = torch.randint(17,(steps,),generator=torch.Generator().manual_seed(58))
    elapsed = [0.,0.]
    avg = None
    size = int(lens[val].sum())
    print("steps",steps,"unused tail",count%2048,flush=True)
    with cache.open("rb") as f:
        for i in range(steps+1):
            if i in (0,256,1024,steps) or i%4096==0:
                score = evaluate(m,g,val,bos,size)
                line = dict(step=i,tokens=i*2048,gpt=score[0],srn16=score[1],
                            equilibrium=score[2],gpt_s=elapsed[0],srn_s=elapsed[1])
                with (out/"curve.jsonl").open("a") as log:
                    print(json.dumps(line),file=log)
                print(line,flush=True)
                if i:
                    tmp = out/"writing.pt"
                    torch.save(dict(step=i,gpt=g.state_dict(),srn=m.state_dict(),avg=avg,
                                    optimizer=opt.state_dict(),depths=depths),tmp)
                    tmp.replace(out/"latest.pt")
            if i==steps:
                break
            y = torch.from_numpy(np.fromfile(f,dtype="<u2",count=2048).astype("int64")).view(32,64)
            x,_ = pair(y,bos)
            assert (x[:,0]==bos).all() and torch.equal(x[:,1:],y[:,:-1]) and y.max()<bos
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = g(x,y)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            mid = time.perf_counter()
            m.forced = int(depths[i])
            stats = Conditional.expected(m,y)
            avg = m.update(stats,avg,i)
            del m.forced
            elapsed[0] += mid-start
            elapsed[1] += time.perf_counter()-mid
    saved = torch.load(out/"latest.pt",weights_only=True)
    for model,key in ((m,"srn"),(g,"gpt")):
        assert all(torch.equal(v,saved[key][k]) for k,v in model.state_dict().items())
        torch.save(saved[key],out/(key+".pt"))
    print("PASS final checkpoint equality, MLX peak MiB",mx.get_peak_memory()/2**20,flush=True)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
