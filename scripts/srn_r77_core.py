"""Guarded, unofficial full CORE for a frozen compact SRN."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import time
import zipfile

import mlx.core as mx
import numpy as np
import yaml

from nanochat.srn_repr import encode, emission, transport, objective, predict
from scripts.srn_bpe import restore
from scripts.srn_core import task, render


BPE = "00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
BUNDLE = "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200"
# Add a reviewed R77 arm, directory and checkpoint digest before enabling it.
RUNS = {
    "mix": ("r78mix","14fdd5a4dd9e0717db101b612da30077b629a6537374e785628ac6cb1616eacd"),
    "gpt": ("r59climb","e419709aa95ed5f42a551682c063bd32ef2c584ccce5d906d39429e4a960b14c"),
    "cmfulrwXW": ("r77wide","7fe30a06e2db785134a36980c81b470ffcaa4c045833a34dad89f7297f97145b"),
    "cmfulrwYZ": ("r77multi","9391ba5504cb1b6307099e0073f440624ba634e237f685005224e55e2dc46ef5"),
    "cmfulrw": ("r76full", "5cd3cedba017f1721ce0087d52fd3eacc2b5fd841b54ac99120ba46672202e62"),
}
BOS, WIDTH, DEPTH = 1015, 64, 16


def verified(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return path


class Compact:
    loop = True  # srn_core.task's smallest grouping limit

    def __init__(self, params, arm):
        self.params, self.arm = params, arm
        self.forward = self._gpt if arm=="gpt" else mx.compile(self._forward)

    def _gpt(self,y,at):
        import torch
        ids = torch.from_numpy(np.array(y)).T.long().roll(1,1)
        ids[:,0] = BOS
        logits = self.params(ids).transpose(0,1).reshape(-1,1024)
        return mx.array(logits[torch.from_numpy(np.array(at)).long()].softmax(-1).numpy())

    def _forward(self, y, at):
        p, arm = self.params, self.arm
        x = mx.concatenate([mx.full((1, y.shape[1]), BOS, dtype=y.dtype), y[:-1]])
        if arm=="mix":
            from nanochat.srn_hybrid import head
            a,b,A = head(p,x,DEPTH)
            w = A.reshape(-1,2)[at,:1]
            return (w*mx.softmax(a.reshape(-1,1024)[at],-1)
                    +(1-w)*mx.softmax(b.reshape(-1,1024)[at],-1))
        pi, A, path, g, h = encode(p, x, None, DEPTH, arm)
        if "X" in arm:
            return mx.softmax(g.reshape(-1,1024)[at],axis=-1)
        u = transport(path, emission(p, g, h, arm, y), DEPTH, "cap")
        r = mx.broadcast_to(pi, (y.shape[1], 80))
        priors = []
        for t in range(WIDTH):
            priors.append(r.reshape(-1, 5, 16).sum(1))
            if t < WIDTH-1:
                post = r * mx.tile(u[t], (1, 5))
                r = (post / post.sum(-1, keepdims=True)) @ A
        # Project only requested pre-observation priors through the same
        # two kernels as transport(cap), then marginalize all 1024 outcomes.
        prior = mx.stack(priors).reshape(-1, 1, 16)[at]
        first, last = [k.reshape(-1, 16, 16)[at] for k in path]
        prior = prior @ first
        n = DEPTH-1
        while n:
            if n & 1:
                prior = prior @ last
            n >>= 1
            if n:
                last = last @ last
        emit = emission(p, g.reshape(-1, 1024)[at], h.reshape(-1, 32)[at], arm)
        return (prior @ emit)[:, 0]

    def score(self, rows):
        jobs, sizes = [], []
        for seq, start in rows:
            if not 0 < start < len(seq):
                raise ValueError("invalid continuation")
            sizes.append(len(seq)-start)
            # Slot zero is reserved for BOS (also after upstream cropping).
            if start <= WIDTH:
                jobs.append((seq[1:WIDTH+1], start-1))
            for i in range(max(start, WIDTH+1), len(seq)):
                jobs.append((seq[i-WIDTH+1:i+1], WIDTH-1))
        chunks = []
        for offset in range(0, len(jobs), 32):
            y = np.zeros((WIDTH, 32), np.int32)
            at = []
            for j, (tokens, begin) in enumerate(jobs[offset:offset+32]):
                y[:len(tokens), j] = tokens
                at.extend(range(begin*32+j, len(tokens)*32+j, 32))
            # Bound compiled shapes and full-emission memory.
            for i in range(0, len(at), 128):
                ix = at[i:i+128]
                ids = mx.array(ix + [0]*(128-len(ix)), dtype=mx.int32)
                prob = self.forward(mx.array(y), ids)[:len(ix)]
                target = mx.array(y.ravel()[ix])
                loss = -mx.log(mx.take_along_axis(prob, target[:, None], axis=1)[:, 0])
                hit = mx.argmax(prob, axis=1) == target
                mx.eval(loss, hit)
                chunks.append(np.stack([np.asarray(loss), np.asarray(hit)], axis=1))
        values = np.concatenate(chunks)
        if not np.isfinite(values).all() or len(values) != sum(sizes):
            raise ValueError("invalid CORE scores")
        return np.split(values, np.cumsum(sizes)[:-1])


def preflight(tok, engine):
    if tok.get_bos_token_id() != BOS:
        raise ValueError("unexpected BOS")
    p, arm = engine.params, engine.arm
    def oracle_probs(x):
        if arm=="mix":
            from nanochat.srn_hybrid import predict as reference
            return reference(p,x)
        if arm=="gpt":
            import torch
            ids = torch.from_numpy(np.array(x)).T.long()
            return mx.array(p(ids).softmax(-1).transpose(0,1).numpy())
        return predict(p,x,None,DEPTH,arm)
    seq = [BOS] + tok.encode("A river winds through the forest. "*20)[:67]
    y = mx.array(seq[1:65], dtype=mx.int32)[:, None]
    x = mx.array(seq[:64], dtype=mx.int32)[:, None]
    oracle = np.asarray(oracle_probs(x))[:, 0]
    np.testing.assert_allclose(oracle.sum(1), 1, atol=2e-5)
    at = mx.arange(WIDTH)
    prob = np.asarray(engine.forward(y, at))
    np.testing.assert_allclose(prob, oracle, atol=2e-6, rtol=2e-4)
    for cut in (0, 31, 62):
        changed = mx.concatenate([y[:cut], (y[cut:]+1) % BOS])
        probe = np.asarray(engine.forward(changed, at))
        np.testing.assert_allclose(probe[:cut+1], prob[:cut+1], atol=1e-7)
        if np.max(abs(probe[cut+1:]-prob[cut+1:])) < 1e-5:
            raise ValueError("unresponsive suffix")
    values = engine.score([(seq, 1)])[0]
    if arm=="mix":
        from nanochat.srn_hybrid import nll
        expected = nll(p,x,None,y,DEPTH).item()
    elif arm=="gpt":
        import torch
        expected = p(*(torch.from_numpy(np.array(z)).T.long().contiguous() for z in (x,y))).item()
    else:
        expected = objective(p,x,None,y,DEPTH,arm).item()
    np.testing.assert_allclose(values[:64,0].mean(),expected,atol=2e-5)
    for i in range(65, len(seq)):
        context = mx.array([BOS]+seq[i-63:i], dtype=mx.int32)[:, None]
        oracle = np.vstack([oracle, np.asarray(oracle_probs(context))[-1, 0]])
    np.testing.assert_allclose(values[:, 0], -np.log(oracle[np.arange(len(values)), seq[1:]]),
                               atol=3e-5)
    np.testing.assert_array_equal(values[:, 1], oracle.argmax(1) == seq[1:])
    meta = dict(task_type="multiple_choice", num_fewshot=0, continuation_delimiter=" ")
    item = dict(query="Copper", choices=["red", "blue"])
    if render(tok, [dict(item, gold=0)], 0, meta) != render(tok, [dict(item, gold=1)], 0, meta):
        raise ValueError("gold affected prompts")
    item = dict(context_options=["a cat","a dog"],continuation="ran away")
    meta["task_type"] = "schema"
    if render(tok,[dict(item,gold=0)],0,meta)!=render(tok,[dict(item,gold=1)],0,meta):
        raise ValueError("schema gold affected prompts")
    print("PASS compact CORE: pins, predict, objective, shifted windows, prefix and gold isolation",
          flush=True)


def main(data, arm="cmfulrw"):
    """Called by the guarded runner with data pointing to H22/r22."""
    data = Path(data)
    mx.set_cache_limit(32<<20)
    folder, digest = RUNS[arm]
    run = data / folder
    bundle = verified(data / "nano_bundle.zip", BUNDLE)
    tok = restore(verified(run / "bpe.json", BPE))
    if arm=="gpt":
        import torch
        from nanochat.gpt import GPT, GPTConfig
        torch.set_num_threads(4)
        params = GPT(GPTConfig(sequence_len=64,vocab_size=1024,n_layer=2,n_embd=32,
                               n_head=1,n_kv_head=1,window_pattern="L"),pad_vocab_size_to=1)
        params.load_state_dict(torch.load(verified(run/"gpt.pt",digest),map_location="cpu",
                                          weights_only=True),strict=True)
        params.eval().requires_grad_(False)
    else:
        params = mx.load(str(verified(run / f"{arm}-final.npz", digest)))
    engine = Compact(params, arm)
    preflight(tok, engine)
    results = []
    with zipfile.ZipFile(bundle) as z:
        tasks = yaml.safe_load(z.read("eval_bundle/core.yaml"))["icl_tasks"]
        baselines = {r["Eval Task"]: float(r["Random baseline"])/100 for r in
                     csv.DictReader(io.StringIO(z.read("eval_bundle/eval_meta_data.csv").decode()))}
        if len(tasks) != 22 or any("math" in t["dataset_uri"].lower() for t in tasks):
            raise ValueError("unexpected CORE manifest")
        for i, spec in enumerate(tasks):
            t0 = time.perf_counter()
            label = spec["label"]
            meta = dict(task_type=spec["icl_task_type"], num_fewshot=spec["num_fewshot"][0],
                        continuation_delimiter=spec.get("continuation_delimiter", " "))
            with z.open("eval_bundle/eval_data/"+spec["dataset_uri"]) as f:
                examples = [json.loads(line) for line in f]
            random.Random(1337).shuffle(examples)
            n = len(examples)
            correct, empty = task(tok, engine, examples, meta, range(n))
            b = baselines[label]
            score = (float(np.float32(correct/n))-b)/(1-b)
            results.append(score)
            print(json.dumps(dict(arm=arm, task=i, label=label, correct=correct, n=n,
                                  empty=empty, baseline=b, centered=score,
                                  seconds=round(time.perf_counter()-t0, 3))), flush=True)
    mean = sum(results)/22
    print("Unofficial CORE", arm, mean, flush=True)
    return mean


if __name__=="__main__":
    import sys
    main(sys.argv[1],sys.argv[2])
