"""Frozen R105 evaluation: data arm sha [joint]. No checkpoint selection."""
import argparse
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
import torch

from nanochat.cfn_compact import expand, initial
from nanochat.cfn_wide import predict
from scripts.cfn105_train import check
from scripts.srn_r97_audit import outcomes
from scripts.cfn_joint import cropped, graphs, transfer
from scripts.cfn_quality import prompts, restore, digest, compare
from scripts.srn_r102_audit import evaluate, validation
from scripts.cfn_r104 import shifted, initial as wide_initial, check as wide_check


COMMON = ("When ice melts, it turns into", "To unlock a door, you use a",
          "When it rains, people carry an", "To see in the dark, turn on the")


def quality(p, fresh, tok):
    questions = tuple(prompts) + COMMON
    seq = [[1015] + tok.encode(q) for q in questions]
    starts = list(map(len, seq))
    assert max(starts) + 24 <= 64
    rows = mx.arange(len(seq))
    for step in range(24):
        x = mx.array(np.asarray([s + [0]*(64-len(s)) for s in seq], np.int32).T)
        t = mx.array([len(s)-1 for s in seq])
        dist = predict(p, x)[rows, t]
        compare(dist.sum(-1), mx.ones((len(seq),)), 6e-6, 0)
        if step == 0:
            assert mx.abs(dist - predict(fresh, x)[rows, t]).max().item() > 1e-4
            for i, s in enumerate(seq):
                compare(dist[i], predict(p, mx.array(s)[:, None], "scan")[0, -1],
                        2e-5, 1e-4)
        for s, token in zip(seq, dist.argmax(-1).tolist()):
            s.append(token)
    for q, s, n in zip(questions, seq, starts):
        replay = predict(p, mx.array(s[:-1])[:, None], "scan")[0, n-1:]
        assert replay.argmax(-1).tolist() == s[n:]
        print(repr(q), "->", repr(tok.decode(s[n:])), flush=True)
    print("PASS fresh-weight intervention and cropped causal scan replay", flush=True)
    return seq[0][:starts[0]], seq[0]


def speed(p, prefix, expected):
    @mx.compile
    def step(w, x, at):
        return mx.argmax(predict(w, x)[0, at])

    samples = []
    for i in range(64):
        seq = prefix.copy()
        start = perf_counter()
        for j in range(24):
            x = mx.array(seq + [0]*(64-len(seq)))[:, None]
            seq.append(step(p, x, mx.array(len(seq)-1)).item())
            if j == 0:
                first = perf_counter()
        end = perf_counter()
        assert seq == expected
        if i >= 4:
            samples.append((1000*(first-start), 23/(end-first), 24/(end-start)))
    print(mx.default_device(), repr(prompts[0]), len(prefix), "inputs including BOS",
          "warm expanded weights, n", len(samples),
          "p10/50/90 rows; first ms, decode tok/s, overall tok/s",
          np.percentile(samples, [10, 50, 90], axis=0).round(3), flush=True)


def paired(data,val,lengths,bits,joint):
    # Paired non-overlapping blocks of 20 consecutive windows (1620 total).
    if joint:
        root=data/"r104joint/joint.npz"
        assert digest(root)=="79ee3a813746af223c76c075c60c40e4ec8d57b7660486c812c1f812ee87e3db"
        baseline=1.89804832
    else:
        root=data/"r104full/exits.npz"
        assert digest(root)=="379aee8fa08aa5839956abbb39a9da61166b1be6c1ba828a8ce87888c1fc74f8"
        baseline=1.90140438
    w=mx.load(str(root))
    read=mx.compile(lambda x:predict(w,x))
    base=[]
    for x,_,y in map(shifted,val.split(32)):
        base.append(np.asarray(-mx.log2(mx.take_along_axis(read(x),y.T[...,None],-1)[...,0])))
    ref=np.concatenate(base).astype(float)
    assert ref.shape==bits.shape and abs(ref.sum()/262007-baseline)<1e-5
    diff=(bits-ref).reshape(-1,1280).sum(1)
    size=lengths.reshape(-1,1280).sum(1)
    ix=np.random.default_rng(105).integers(len(size),size=(5000,len(size)))
    print("delta vs R104", "joint" if joint else "full", "BPB",diff.sum()/size.sum(),"paired block 95%",
          np.quantile(diff[ix].sum(1)/size[ix].sum(1),[.025,.975]),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("arm", choices=[*'abcdes','r104'])
    parser.add_argument("sha")
    parser.add_argument("stage", nargs="?", choices=["joint"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    mx.set_cache_limit(48 << 20)
    base=args.arm=="r104"
    if base:
        wide_check()
    else:
        check(args.arm)
    f = np.eye(10)[[7, 1, 7, 7]]
    f[2, 4], f[3, 4] = 1, 2
    full, choice = outcomes(f, np.tile([5,7],(4,1)), np.ones(4,int))
    assert full.tolist()==[True,False,False,False] and choice.tolist()==[True,False,True,True]
    name = "r105" + args.arm + (args.stage or "")
    if base:
        name="r104"+(args.stage or "full")
    path = args.data / name / ("joint.npz" if args.stage else "exits.npz")
    bpe = args.data / "r104full/bpe.json"
    assert digest(path) == args.sha
    assert digest(bpe) == "00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    raw = mx.load(str(path))
    fresh = wide_initial() if base else initial(args.arm)
    assert raw.keys() == fresh.keys()
    assert all(raw[k].shape == fresh[k].shape for k in raw)
    p = raw if base else expand(raw)
    mx.eval(p)
    assert all(mx.isfinite(v).all().item() for weights in (raw, p) for v in weights.values())
    print(name, args.sha, "raw parameters", sum(v.size for v in raw.values()),
          "expanded elements", sum(v.size for v in p.values()), flush=True)
    tok = restore(bpe)
    prefix, expected = quality(p, fresh if base else expand(fresh), tok)
    val, lengths = validation(args.data)
    test = graphs(tok)
    bits=evaluate(name, lambda x: predict(p, x), val, test)
    paired(args.data,val,lengths,bits,bool(args.stage))
    cropped(p, tok, test, "R87")
    cropped(p, tok, transfer(tok), "transfer")
    speed(p, prefix, expected)


if __name__ == "__main__":
    main()
