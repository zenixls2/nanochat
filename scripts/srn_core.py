"""Evaluate the frozen pilot SRN with nanochat's CORE prompts and scoring.

Batch equal length buckets and project only the positions used by CORE.
The token distribution at each of those positions still covers the vocabulary.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import random
import time
import zipfile

import mlx.core as mx
import numpy as np
import torch
import yaml
from nanochat import core_eval as core
from nanochat.srn import SRN
from scripts.srn_bpe import restore
from scripts.srn_checks import verify, check_causal


def render(tok, data, idx, meta):
    # Match evaluate_example, including indices after random.Random(1337).shuffle.
    shots = meta["num_fewshot"]
    refs = []
    if shots:
        choices = random.Random(1234+idx).sample(range(len(data)-1), shots)
        refs = [data[j+(j >= idx)] for j in choices]
    render_fn, pack = {
        "multiple_choice": (core.render_prompts_mc, core.batch_sequences_mc),
        "schema": (core.render_prompts_schema, core.batch_sequences_schema),
        "language_modeling": (core.render_prompts_lm, core.batch_sequences_lm),
    }[meta["task_type"]]
    prompts = render_fn(data[idx], meta["continuation_delimiter"], refs)
    # The same ordinary tokenizer without a per-example thread pool.
    class Serial:
        def get_bos_token_id(self):
            return tok.get_bos_token_id()
        def __call__(self, texts, prepend):
            return [tok.encode(s, prepend=prepend) for s in texts]
    tokens, starts, ends = pack(Serial(), prompts)
    rows = []
    for seq, start, end in zip(tokens, starts, ends, strict=True):
        cut = max(0, len(seq)-2048)
        if not cut < start <= end <= len(seq):
            raise ValueError(("invalid continuation", idx, cut, start, end))
        if start == end and meta["task_type"] != "multiple_choice":
            raise ValueError(("empty target", idx))
        rows.append((seq[cut:], start-cut))
    return rows


class Filter:
    def __init__(self, model):
        self.pi, self.a, self.b = [mx.array(v.numpy()) for v in
                                    (model.pi, model.operator(), model.b)]
        self.d = model.d
        self.k = model.k
        # MLX graph kept bounded even for long prompts.
        k, d = model.k, model.d
        def scan(p, x, a, e):
            out = []
            for i in range(32):
                out.append(p.reshape(-1, k, d).sum(1))
                u = p*e[x[i]]
                p = (u/u.sum(1, keepdims=True))@a
            return p, mx.stack(out)
        self.scan = mx.compile(scan)
        self.emit = mx.tile(self.b.T, (1, self.k))
        self.conditional = hasattr(model, "gate")
        self.loop = hasattr(model, "clock")
        self.query = hasattr(model, "query")
        if self.loop:
            if self.query:
                self.Q,self.K,self.C = [mx.array(v.numpy()) for v in
                                        (model.query,model.key,model.clock)]
            else:
                assert model.memory
                self.read = mx.array(model.read.numpy())
                self.kernel = self.read[:,0:1]*mx.array(model.kernel().numpy())
            self.value = mx.array(model.value.numpy())
            def scan_loop(p,a,likelihood):
                out = []
                for i in range(32):
                    out.append(p.reshape(-1,k,d).sum(1))
                    u = p*mx.tile(likelihood[i],(1,k))
                    p = (u/u.sum(1,keepdims=True))@a
                return p,mx.stack(out)
            self.scan_loop = mx.compile(scan_loop)
        self.dynamic = hasattr(model, "route")
        self.retain = hasattr(model, "hold")
        if self.retain:
            self.jump = mx.array((model.u @ model.hold[:,:,1]).numpy())
            self.routes = model.lag.tolist()
            self.lags, self.bos = model.lags, model.bos
        if self.dynamic:
            self.a = self.a*float(model.route[0])
            self.jump = mx.array((model.u@model.v).numpy())
            self.routes = model.route[1:].tolist()
            self.lags, self.bos = model.lags, model.bos
        if self.conditional:
            assert model.mode == "both"
            self.gate = mx.log(mx.array(model.gate.numpy()))
            def scan_cond(p, x, a, e, z, jump):
                out = []
                for i in range(32):
                    out.append(p.reshape(-1, k, d).sum(1)/z[i])
                    u = p*e[x[i]]/mx.tile(z[i], (1, k))
                    f = u/u.sum(1, keepdims=True)
                    if self.retain:
                        carry = f*jump[i]
                        p = (f-carry)@a+carry
                    else:
                        p = f@a
                    if self.dynamic:
                        p = p+jump[i]
                return p, mx.stack(out)
            self.scan_cond = mx.compile(scan_cond)

    def factors(self, prev, trace):
        g = self.gate
        return mx.exp(g[prev//32]+g[32+prev%32]+g[64]*(1-trace[..., None])+g[65]*trace[..., None])

    def score(self, rows):
        # Predict seq[t+1] before observing it. Dropped leftmost element is
        # the BOS slot, exactly as in SRN.forward after upstream cropping.
        # Round up to a small family of batch sizes for the Metal compiler.
        n = ((len(rows)+31)//32)*32
        length = ((max(len(s) for s,_ in rows)-1+31)//32)*32
        ids = np.zeros((length, n), dtype=np.int32)
        pos, sizes = [], []
        for j,(seq, start) in enumerate(rows):
            ids[:len(seq)-1, j] = seq[1:]
            pos.extend(range((start-1)*n+j, (len(seq)-1)*n+j, n))
            sizes.append(len(seq)-start)
        p = mx.broadcast_to(self.pi, (n, self.pi.size))
        parts = []
        x = mx.array(ids)
        if self.dynamic or self.retain:
            history = mx.concatenate([mx.full((max(self.lags),n), self.bos, dtype=mx.int32), x])
        if self.conditional:
            prev = np.roll(ids, 1, axis=0)
            prev[0, :len(rows)] = [s[0] for s,_ in rows]
            trace = np.empty_like(prev, dtype=np.float32)
            r = np.zeros(n, dtype=np.float32)
            for t, bit in enumerate((prev%2).astype(np.float32)):
                r = (r+bit)*.5
                trace[t] = r
            prev, trace = mx.array(prev), mx.array(trace)
        if self.loop:
            sums = mx.zeros((n,4,self.d))
            denom = mx.zeros((n,4))
        for i in range(0, length, 32):
            if self.conditional:
                D = self.factors(prev[i:i+32], trace[i:i+32])
                z = D.reshape(-1, 1024) @ self.b.T
                j = mx.array(0.)
                if self.dynamic or self.retain:
                    for lag,w in zip(self.lags,self.routes,strict=True):
                        u = i+max(self.lags)-lag
                        j = j+w*self.jump[history[u:u+32]]
                if self.loop:
                    tokens = prev[i:i+32]
                    if self.query:
                        context = prev[i-1:i+31] if i else mx.concatenate([tokens[:1],tokens[:-1]])
                        key = self.K.T[context]
                    else:
                        key = 1.+7.*((tokens%4)[...,None]==mx.arange(4))
                    vs = sums+mx.cumsum(key[...,None]*self.value[tokens][:,:,None,:],axis=0)
                    zs = denom+mx.cumsum(key,axis=0)
                    sums,denom = vs[-1],zs[-1]
                    H = (vs/zs[...,None]).reshape(-1,4,self.d)
                    e = self.b.T[x[i:i+32].flatten()]/z
                    if self.query:
                        likelihood = e*self.C[:,0]
                        for d in (1,2,3):
                            e = (H*e[:,None,:]).sum(2)@self.Q.T
                            likelihood = likelihood+e*self.C[:,d]
                    else:
                        likelihood = e@self.kernel.T+(H*e[:,None,:]).sum(2)@self.read[:,1:].T
                    p,orig = self.scan_loop(p,self.a,likelihood.reshape(32,n,self.d))
                    f = orig.reshape(-1,self.d)
                    if self.query:
                        dest = f*self.C[:,3]
                        for d in (2,1,0):
                            dest = f*self.C[:,d]+((dest@self.Q)[...,None]*H).sum(1)
                    else:
                        dest = f@self.kernel+((f@self.read[:,1:])[...,None]*H).sum(1)
                    q = (dest/z).reshape(32,n,self.d)
                    mx.eval(sums,denom)
                else:
                    p, q = self.scan_cond(p, x[i:i+32], self.a, self.emit, z.reshape(32,n,self.d), j)
                mx.eval(p, q)
            else:
                p, q = self.scan(p, x[i:i+32], self.a, self.emit)
            parts.append(q)
            if i % 256 == 224:
                mx.eval(p, *parts[-8:])
        if not pos:
            raise ValueError("no scored positions")
        at = mx.array(pos)
        prior = mx.concatenate(parts).reshape(-1, self.d)[at]
        target = x.flatten()[at]
        outcomes = []
        for i in range(0, len(pos), 2048):
            prob = prior[i:i+2048] @ self.b
            if self.conditional:
                ix = at[i:i+2048]
                prob = prob*self.factors(prev.flatten()[ix], trace.flatten()[ix])
            prob = prob/prob.sum(1, keepdims=True)
            y = target[i:i+2048]
            loss = -mx.log(mx.take_along_axis(prob, y[:, None], axis=1).flatten())
            hit = mx.argmax(prob, axis=1) == y
            mx.eval(loss, hit)
            outcomes.append(np.stack([np.asarray(loss), np.asarray(hit)], axis=1))
        arr = np.concatenate(outcomes)
        assert np.isfinite(arr).all()
        return np.split(arr, np.cumsum(sizes)[:-1])


def decide(values, lm):
    if lm:
        return bool(values[0][:, 1].all())
    assert all(len(a) for a in values)
    means = [float(a[:, 0].mean()) for a in values]
    return means.index(min(means))


def weighted_rows(rows):
    if all(len(seq) > start for seq, start in rows):
        return rows, 0
    # Avoid upstream's NaN loss: shift the shared MC boundary back by
    # one token for every choice and report how often this was necessary.
    rows = [(seq, start-1) for seq,start in rows]
    assert all(0 < start < len(seq) for seq,start in rows)
    return rows, 1


def validate(tok, net, engine):
    # Compare the whole projected continuation to the upstream slow path.
    for kind, item in [
        ("multiple_choice", dict(query="Copper", choices=["red", "blue"], gold=0)),
        ("multiple_choice", dict(query="A", choices=["red fox", "red", "red bear"], gold=0)),
        ("multiple_choice", dict(query="A", choices=["red", "red fox", "red bear"], gold=0)),
        ("schema", dict(context_options=["a cat", "a dog"], continuation="ran away", gold=1)),
        ("language_modeling", dict(context="River", continuation="water")),
    ]:
        data = [item, dict(item), dict(item)]
        meta = dict(task_type=kind, num_fewshot=1, continuation_delimiter=" ")
        rows = render(tok, data, 1, meta)
        if "gold" in item:
            data[1] = dict(item, gold=1-item["gold"])
            assert rows == render(tok, data, 1, meta)
        rows, shifted = weighted_rows(rows)
        estimated = engine.score(rows)
        for (seq, start), values in zip(rows, estimated, strict=True):
            x = torch.tensor([seq])
            loss, pred = core.forward_model(net, x)
            np.testing.assert_allclose(values[:, 0], loss[0, start-1:-1], atol=2e-5)
            np.testing.assert_array_equal(values[:, 1], pred[0, start-1:-1] == x[0, start:])
        lm = kind == "language_modeling"
        pred = decide(estimated, lm)
        if shifted:
            assert all(len(a) for a in estimated)
            continue
        assert (pred if lm else pred == data[1]["gold"]) == core.evaluate_example(
            1, net, tok, data, "cpu", meta)
    # Beyond 256 positions, compare with the original PyTorch filter.
    seq = [tok.get_bos_token_id()]+tok.encode("The forest grew. "*100)
    assert len(seq) > 256
    values = engine.score([(seq, 1)])[0]
    loss, pred = core.forward_model(net, torch.tensor([seq]))
    np.testing.assert_allclose(values[:, 0], loss[0, :-1], atol=3e-5)
    np.testing.assert_array_equal(values[:,1], pred[0,:-1].numpy() == seq[1:])
    # A later symbol cannot change the likelihood assigned to earlier ones.
    changed = seq.copy()
    changed[-2] = (seq[-2]+1)%256
    np.testing.assert_allclose(values[:-2], engine.score([(changed, 1)])[0][:-2], atol=1e-6)
    print("PASS CORE: gold isolation, all task types, long scan and torch parity", flush=True)


def task(tok, engine, data, meta, indices):
    lm = meta["task_type"] == "language_modeling"
    right = empty = 0
    def collect(group):
        vals = iter(engine.score([r for _,rows in group for r in rows]))
        decisions = [(idx, decide([next(vals) for _ in rows], lm)) for idx, rows in group]
        return sum(int(p if lm else p == data[i]["gold"]) for i, p in decisions)
    group, n, longest = [], 0, 0
    for i in indices:
        rows, shifted = weighted_rows(render(tok, data, i, meta))
        empty += shifted
        width = max(len(s) for s,_ in rows)
        limit = 64 if engine.loop else (128 if engine.conditional else 512)
        if n and ((n+len(rows))*max(width, longest) > 131072 or n >= limit):
            right += collect(group)
            group, n, longest = [], 0, 0
        group.append((i, rows))
        n += len(rows)
        longest = max(longest, width)
    return right+collect(group), empty


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("run", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--both", action="store_true")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--retain", action="store_true")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--query", action="store_true")
    p.add_argument("--tasks", nargs="+", type=int, default=list(range(22)))
    p.add_argument("--cap", type=int, default=-1)
    p.add_argument("--part", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    args = p.parse_args()
    part, parts = args.part
    if not 0 <= part < parts or (parts > 1 and args.cap > 0):
        p.error("parts are zero-based shards of uncapped data")
    torch.set_num_threads(2)
    mx.set_cache_limit((16 if args.loop or args.query else 64) << 20)
    verify(True)
    tok = restore(args.run/"bpe.json")
    if args.query:
        from nanochat.srn_query import Query
        from scripts.srn_query_checks import verify_query
        from scripts.srn_cond_checks import verify_conditional
        verify_conditional("both")
        verify_query()
        state = torch.load(args.run/"Query.pt",weights_only=True)
        model = Query(1024,96,2,2048,tok.get_bos_token_id())
    elif args.loop:
        from nanochat.srn_loop import Loop
        from scripts.srn_loop_checks import verify_loop
        from scripts.srn_cond_checks import verify_conditional
        verify_conditional("both")
        verify_loop(True)
        state = torch.load(args.run/"Loop.pt",weights_only=True)
        model = Loop(1024,96,2,2048,tok.get_bos_token_id(),True)
    elif args.retain:
        from nanochat.srn_retain import Retain
        from scripts.srn_retain_checks import verify_retain
        from scripts.srn_cond_checks import verify_conditional
        verify_conditional("both")
        verify_retain()
        state = torch.load(args.run/"Retain.pt", weights_only=True)
        model = Retain(1024,96,2,2048,tok.get_bos_token_id())
    elif args.dynamic:
        from nanochat.srn_dynamic import Dynamic
        from scripts.srn_dynamic_checks import verify_dynamic
        from scripts.srn_cond_checks import verify_conditional
        verify_conditional("both")
        verify_dynamic()
        state = torch.load(args.run/"Dynamic.pt", weights_only=True)
        model = Dynamic(1024,96,2,2048,tok.get_bos_token_id())
    elif args.both:
        from nanochat.srn_conditional import Conditional
        from scripts.srn_cond_checks import verify_conditional
        verify_conditional("both")
        state = torch.load(args.run/"Conditional.pt", weights_only=True)
        model = Conditional(1024, 96, 2, 2048, tok.get_bos_token_id(), "both")
    else:
        state = torch.load(args.run/"SRN.pt", weights_only=True)
        model = SRN(1024, state["b"].shape[0], 2, 2048)
    model.load_state_dict(state, strict=True)
    for v in model.buffers():
        assert (v>0).all()
        if v is not getattr(model, "gate", None):
            torch.testing.assert_close(v.sum(-1), torch.ones_like(v[...,0]))
    check_causal(model, torch.tensor([[tok.get_bos_token_id(), 1, 7, 3]]))
    engine = Filter(model)
    validate(tok, model, engine)
    with args.bundle.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200"
    core.Template = lru_cache(3)(core.Template)
    with zipfile.ZipFile(args.bundle) as z:
        tasks = yaml.safe_load(z.read("eval_bundle/core.yaml"))["icl_tasks"]
        baselines = {r["Eval Task"]: float(r["Random baseline"])/100
                     for r in csv.DictReader(io.StringIO(z.read("eval_bundle/eval_meta_data.csv").decode()))}
        assert len(tasks) == 22
        results = []
        for i in args.tasks:
            t0 = time.perf_counter()
            spec = tasks[i]
            label, uri = spec["label"], spec["dataset_uri"]
            assert "math" not in uri.lower()
            meta = dict(task_type=spec["icl_task_type"], num_fewshot=spec["num_fewshot"][0],
                        continuation_delimiter=spec.get("continuation_delimiter", " "))
            with z.open("eval_bundle/eval_data/"+uri) as f:
                data = [json.loads(line) for line in f]
            random.Random(1337).shuffle(data)
            if args.cap > 0:
                data = data[:args.cap]
            indices = range(part, len(data), parts)
            correct, empty = task(tok, engine, data, meta, indices)
            b = baselines[label]
            score = (float(np.float32(correct/len(indices)))-b)/(1-b)
            results.append(score)
            print(json.dumps(dict(task=i, label=label, correct=correct, n=len(indices), total=len(data), empty=empty,
                                  part=part, parts=parts, baseline=b, centered=score,
                                  seconds=round(time.perf_counter()-t0, 3))), flush=True)
        if parts == 1 and sorted(args.tasks) == list(range(22)):
            print("CORE" if args.cap < 1 else "capped CORE", sum(results)/22)


if __name__ == "__main__":
    main()
