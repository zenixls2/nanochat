"""Small, paired byte-level nanochat experiment on Apple Silicon."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import mlx.core as mx
import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat.srn import SRN
from nanochat.loss_eval import evaluate_bpb
from scripts.srn_checks import verify, check_causal


def read(root, split):
    pins = dict(train="820bbf0b6bee6adc0b19443f82fbdf93f4b24385ac00d232e4e2ddafd7b7e97a",
                validation="bc0914ff0710cdbd97964282e73097d423303416a99a34615ed12e6bee8c5094")
    raw = (root / f"{split}.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pins[split]:
        raise ValueError(f"unexpected {split} corpus")
    text = "".join(json.loads(gzip.decompress(raw))).encode()
    return torch.frombuffer(bytearray(text), dtype=torch.uint8)


def pair(y):
    x = y.roll(1, 1)
    x[:, 0] = 256
    return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--sites", type=int, default=96)
    parser.add_argument("--torch-srn", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or not 2 <= args.sites <= 256:
        parser.error("steps > 0 and 2..256 sites required")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    mx.set_cache_limit(64 << 20)
    assert mx.default_device() == mx.gpu
    verify(True)
    length, batch = 64, 32
    srn = SRN(257, args.sites, 2, length)
    gpt = GPT(GPTConfig(sequence_len=length, vocab_size=257, n_layer=2,
                        n_embd=32, n_head=1, n_kv_head=1, window_pattern="L"),
              pad_vocab_size_to=1)
    gpt.init_weights()
    x = torch.tensor([[256, 9, 7, 1]])
    check_causal(gpt, x)
    with torch.no_grad():
        saved = gpt.lm_head.weight.clone()
        before = gpt(x)
        gpt.lm_head.weight.zero_()
        assert gpt(x).abs().max() == 0 and before.abs().max() > 0
        gpt.lm_head.weight.copy_(saved)
    print("PASS GPT: causal prefix, head intervention, per-token CE")
    train = read(args.data, "train")
    val = read(args.data, "validation")[:65536].long().view(-1, length)
    token_bytes = torch.ones(257, dtype=torch.long)
    token_bytes[-1] = 0
    opt = torch.optim.AdamW(gpt.parameters(), lr=.004)
    rng = torch.Generator().manual_seed(81)
    print("sites", args.sites, "training bytes", batch*length*args.steps,
          "SRN weights", sum(t.numel() for t in srn.buffers()),
          "GPT weights", sum(t.numel() for t in gpt.parameters()))
    elapsed = [0., 0.]
    avg = None
    args.output.mkdir(parents=True, exist_ok=False)
    for step in range(args.steps+1):
        if step in (0, args.steps//2, args.steps):
            for j, model in enumerate((srn, gpt)):
                samples = [pair(b) for b in val.split(batch)]
                model.eval()
                score = evaluate_bpb(model, samples, len(samples), token_bytes)
                assert math.isfinite(score)
                print(step, type(model).__name__, "val_bpb", score,
                      "train_seconds", round(elapsed[j], 4), flush=True)
                model.train()
        if step == args.steps:
            break
        start = torch.randint(len(train)-length+1, (batch, 1), generator=rng)
        x, y = pair(train[start+torch.arange(length)].long())
        tic = time.perf_counter()
        counts = srn.expected(y, metal=not args.torch_srn)
        if avg is None:
            avg = counts
        else:
            for a, b in zip(avg, counts):
                a.lerp_(b, (step+1)**-.6)
        srn.maximize(avg)
        mid = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        gpt(x, y).backward()
        opt.step()
        elapsed[0] += mid-tic
        elapsed[1] += time.perf_counter()-mid
    for model in (srn, gpt):
        path = args.output / (type(model).__name__+".pt")
        torch.save(model.state_dict(), path)
        with torch.no_grad():
            expected = model(x[:2])
            model.load_state_dict(torch.load(path, weights_only=True))
            torch.testing.assert_close(model(x[:2]), expected)
    print("PASS weight replay; MLX peak MiB", mx.get_peak_memory()/2**20)


if __name__ == "__main__":
    main()
