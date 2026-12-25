"""Matched MPS precision controls for the small nanochat GPT in R06."""
import argparse
import os
from pathlib import Path
import time
import torch
from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, GPTConfig
from nanochat.loss_eval import evaluate_bpb
from scripts.srn_bpe import restore
from scripts.srn_checks import check_causal
from scripts.srn_mac import pair, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("ranks", type=Path)
    args = p.parse_args()
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tok = restore(args.ranks)
    bos = tok.get_bos_token_id()
    lengths = torch.tensor([len(tok.decode_single_token_bytes(i)) if i < bos else 0
                            for i in range(1024)], dtype=torch.long)
    def split(name):
        raw = read(args.data, name).numpy().tobytes()
        ids = torch.tensor(tok.encode(raw.decode()))
        assert lengths[ids].sum() == len(raw) and int(ids.max()) < bos
        return ids
    train, val = split("train"), split("validation")
    n = int((lengths[val].cumsum(0) <= 65536).sum())//64*64
    assert lengths[val[:n]].sum() == 65405
    val = val[:n].view(-1, 64)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=1024, n_layer=2, n_embd=32,
                          n_head=1, n_kv_head=1, window_pattern="L"), pad_vocab_size_to=1)
    model.init_weights()
    model.to("mps")
    assert model.transformer.wte.weight.dtype == COMPUTE_DTYPE
    x, y = pair(val[:2], bos)
    assert torch.equal(x[:, 1:], y[:, :-1])
    x = x.to("mps")
    check_causal(model, x)
    with torch.no_grad():
        original = model.lm_head.weight.clone()
        assert model(x).abs().max().item() > 0
        model.lm_head.weight.zero_()
        assert model(x).abs().max().item() == 0
        model.lm_head.weight.copy_(original)
    print("PASS MPS causal, CE, head intervention, data", COMPUTE_DTYPE, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    gen = torch.Generator().manual_seed(81)
    peak = [0, 0]
    def measure():
        peak[0] = max(peak[0], torch.mps.current_allocated_memory())
        peak[1] = max(peak[1], torch.mps.driver_allocated_memory())
    consumed = 0
    torch.mps.synchronize()
    start = time.perf_counter()
    for i in range(1024):
        pos = torch.randint(len(train)-64+1, (32, 1), generator=gen)
        x, y = pair(train[pos+torch.arange(64)], bos)
        consumed += int(lengths[y].sum())
        opt.zero_grad(set_to_none=True)
        loss = model(x.to("mps"), y.to("mps"))
        measure()
        loss.backward()
        opt.step()
        measure()
        if i == 63:
            torch.mps.synchronize()
            warm = time.perf_counter()
    torch.mps.synchronize()
    end = time.perf_counter()
    assert consumed == 5317310
    model.eval()
    samples = [(x.to("mps"), y.to("mps")) for x,y in (pair(b, bos) for b in val.split(32))]
    bpb = evaluate_bpb(model, samples, len(samples), lengths.to("mps"))
    assert 0 < bpb < float("inf")
    print(COMPUTE_DTYPE, "val_bpb", bpb, "train_seconds", end-start,
          "post64_tok_s", (1024-64)*2048/(end-warm), "sampled_tensor_driver_MiB",
          [p/2**20 for p in peak])


if __name__ == "__main__":
    main()
