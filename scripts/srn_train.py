"""Base-only SRN speedrun; no chat SFT or decoding shortcuts."""
import argparse
import time
from pathlib import Path
import torch
import torch.distributed as dist
from nanochat.srn import SRN
from nanochat.common import compute_init, compute_cleanup, get_base_dir
from nanochat.dataset import list_parquet_files, index_to_filename, MAX_SHARD
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit as loader
from nanochat.loss_eval import evaluate_bpb
from scripts.srn_checks import verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", type=int, default=64)
    p.add_argument("--controllers", type=int, default=2)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--val-steps", type=int, default=20)
    o = p.parse_args()
    if min(vars(o).values()) < 1 or o.length < 2:
        p.error("positive arguments and length >= 2 required")
    _, rank, _, world, device = compute_init("cuda")
    torch.set_float32_matmul_precision("highest")
    verify(False, device)
    files = list_parquet_files()
    if len(files) < 2 or Path(files[-1]).name != index_to_filename(MAX_SHARD):
        raise RuntimeError("missing training or reserved validation shard")
    tok = get_tokenizer()
    model = SRN(tok.get_vocab_size(), o.sites, o.controllers, o.length).to(device)
    data = loader(tok, o.batch, o.length, "train", device="cuda")
    def sync():
        torch.cuda.synchronize(device)
        if world > 1:
            dist.barrier()
    sync()
    start = time.perf_counter()
    avg = None
    for i in range(o.steps):
        sums = None
        for _ in range(o.accumulate):
            _, y = next(data)
            values = model.expected(y)
            if sums is None:
                sums = values
            else:
                for a, b in zip(sums, values):
                    a.add_(b)
        for a in sums:
            if world > 1:
                dist.all_reduce(a)
        if avg is None:
            avg = sums
        else:
            for a, b in zip(avg, sums):
                a.lerp_(b, (i+1)**-.6)
        model.maximize(avg)
    sync()
    elapsed = time.perf_counter()-start
    if rank == 0:
        path = Path(get_base_dir()) / f"srn-{time.time_ns()}.pt"
        torch.save(dict(weights=model.state_dict(), config=vars(o)), path)
        print("checkpoint", path, "world", world, "total_training_time", elapsed, flush=True)
    from scripts.base_eval import evaluate_core
    val = loader(tok, o.batch, o.length, "val", device="cuda")
    bpb = evaluate_bpb(model, val, o.val_steps, get_token_bytes(device))
    result = evaluate_core(model, tok, device, max_per_task=-1)
    if rank == 0:
        print("val_bpb", bpb, "core_metric", result["core_metric"])
    compute_cleanup()


if __name__ == "__main__":
    main()
