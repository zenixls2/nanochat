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


def pair(y, bos=256):
    x = y.roll(1, 1)
    x[:, 0] = bos
    return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--sites", type=int, default=96)
    parser.add_argument("--torch-srn", action="store_true")
    parser.add_argument("--bpe", action="store_true")
    parser.add_argument("--emission", choices=("trace", "pair", "both"))
    parser.add_argument("--flat-gates", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--retain", action="store_true")
    parser.add_argument("--loop", choices=("anchor","memory","query","depth","additive","multiplicative"))
    parser.add_argument("--no-shrink", action="store_true")
    args = parser.parse_args()
    depth_fit = args.loop in ("depth","additive","multiplicative")
    if args.loop and (args.retain or args.dynamic or args.flat_gates or args.emission!="both" or args.sites!=96):
        parser.error("loop requires --emission both with 96 sites and no other transition variants")
    if args.retain and (args.dynamic or args.emission != "both" or args.flat_gates):
        parser.error("--retain requires --emission both and excludes --dynamic/--flat-gates")
    if args.no_shrink and not args.dynamic:
        parser.error("--no-shrink requires --dynamic")
    if args.dynamic and (args.emission != "both" or args.flat_gates):
        parser.error("--dynamic requires --emission both with learned gates")
    if args.steps <= 0 or not 1 <= args.sites <= 256:
        parser.error("steps > 0 and 1..256 sites required")
    if args.flat_gates and not args.emission:
        parser.error("--flat-gates requires --emission")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    mx.set_cache_limit(64 << 20)
    assert mx.default_device() == mx.gpu
    verify(True)
    length, batch = 64, 32
    vocab = 1024 if args.bpe else 257
    srn = SRN(vocab, args.sites, 2, length)
    gpt = GPT(GPTConfig(sequence_len=length, vocab_size=vocab, n_layer=2,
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
    val = read(args.data, "validation")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.bpe:
        from scripts.srn_bpe import build
        train, val, token_bytes, bos = build(train, val, args.output/"bpe.json")
    else:
        bos = 256
        val = val[:65536].long().view(-1, length)
        token_bytes = torch.ones(257, dtype=torch.long)
        token_bytes[-1] = 0
    assert token_bytes.shape == (vocab,) and token_bytes[bos] == 0
    if args.emission:
        if not args.bpe or args.torch_srn:
            parser.error("conditional pilot requires --bpe and MLX")
        from nanochat.srn_conditional import Conditional
        from scripts.srn_cond_checks import verify_conditional
        verify_conditional(args.emission)
        srn = Conditional(vocab, args.sites, 2, length, bos, args.emission)
        if args.loop=="query" or depth_fit:
            from nanochat.srn_query import Query
            from scripts.srn_query_checks import verify_query
            verify_query()
            if depth_fit:
                from nanochat.srn_depth import Depth
                from scripts.srn_depth_checks import verify_depth, compare
                verify_depth()
                srn = Depth(vocab,args.sites,2,length,bos)
                if args.loop!="depth":
                    from nanochat.srn_residual import Residual
                    from scripts.srn_depth_checks import verify_residual
                    verify_residual()
                    srn = Residual(vocab,args.sites,2,length,bos,tilt=args.loop=="multiplicative")
                    print("residual",args.loop,"alpha",srn.alpha)
            else:
                srn = Query(vocab,args.sites,2,length,bos)
        elif args.loop:
            from nanochat.srn_loop import Loop
            from scripts.srn_loop_checks import verify_loop
            verify_loop(args.loop=="memory")
            srn = Loop(vocab,args.sites,2,length,bos,args.loop=="memory")
        if args.retain:
            from nanochat.srn_retain import Retain
            from scripts.srn_retain_checks import verify_retain, summarize
            verify_retain()
            srn = Retain(vocab,args.sites,2,length,bos)
        if args.dynamic:
            from nanochat.srn_dynamic import Dynamic
            from scripts.srn_dynamic_checks import verify_dynamic, remote
            verify_dynamic()
            srn = Dynamic(vocab, args.sites, 2, length, bos)
        print("emission", args.emission, "flat", args.flat_gates)
    # In torch a uint8 scalar comparison wraps the integer BOS 256 to 0.
    assert 0 <= int(train.min()) <= int(train.max()) < bos
    assert 0 <= int(val.min()) <= int(val.max()) < bos
    tx, ty = pair(val[:2], bos)
    assert (tx[:, 0] == bos).all() and torch.equal(tx[:, 1:], ty[:, :-1])
    assert not ({a.data_ptr() for a in srn.buffers()} & {p.data_ptr() for p in gpt.parameters()})
    check_causal(srn, tx)
    check_causal(gpt, tx)
    print("PASS disjoint model storage, shifted targets and causal BPE/byte paths")
    opt = torch.optim.AdamW(gpt.parameters(), lr=.004)
    rng = torch.Generator().manual_seed(81)
    print("sites", args.sites, "training targets", batch*length*args.steps,
          "SRN weights", sum(t.numel() for t in srn.buffers()),
          "GPT weights", sum(t.numel() for t in gpt.parameters()))
    elapsed = [0., 0.]
    avg = None
    consumed = 0
    replay = []
    for step in range(args.steps+1):
        if depth_fit and step==args.steps:
            stage = srn.clock.clone()
            tic = time.perf_counter()
            gain = srn.calibrate(replay)
            calibration_time = time.perf_counter()-tic
            elapsed[0] += calibration_time
            print("stage1 weights",stage[0].tolist(),"calibration train batches",len(replay),
                  "seconds",calibration_time,"gain range",float(gain.min()),float(gain.max()))
        if step in (0, args.steps//2, 1024, args.steps):
            for j, model in enumerate((srn, gpt)):
                samples = [pair(b, bos) for b in val.split(batch)]
                model.eval()
                score = evaluate_bpb(model, samples, len(samples), token_bytes)
                assert math.isfinite(score)
                print(step, type(model).__name__, "val_bpb", score,
                      "train_seconds", round(elapsed[j], 4), flush=True)
                model.train()
        if step == args.steps:
            break
        start = torch.randint(len(train)-length+1, (batch, 1), generator=rng)
        x, y = pair(train[start+torch.arange(length)].long(), bos)
        if depth_fit and step>=args.steps-32:
            replay.append(y.clone())
        consumed += int(token_bytes[y].sum())
        tic = time.perf_counter()
        counts = srn.expected(y, metal=not args.torch_srn)
        # Average the data statistics only. Model expectations must use
        # current weights. Scale their row exposures to the running totals.
        data_stats = counts[:5] if args.emission else counts
        if args.retain or args.loop:
            avg = srn.update(counts, avg, step)
        elif args.dynamic:
            avg = srn.update(counts, avg, step, shrink=not args.no_shrink)
        elif avg is None:
            avg = data_stats
        else:
            for a, b in zip(avg, data_stats, strict=True):
                a.lerp_(b, (step+1)**-.6)
        if args.emission and not (args.dynamic or args.retain or args.loop):
            expected = []
            for a, m in zip(avg[3:], counts[5:], strict=True):
                mass = m.sum(-1, keepdim=True)
                expected.append(torch.where(mass>0, m*(a.sum(-1, keepdim=True)/mass.clamp_min(1e-30)), a))
            srn.maximize(avg+expected)
            if args.flat_gates:
                srn.gate.fill_(1.)
        elif not (args.dynamic or args.retain or args.loop):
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
    print("PASS weight replay; MLX peak MiB", mx.get_peak_memory()/2**20, "train bytes", consumed)
    if args.bpe:
        from scripts.srn_cond_checks import diagnostics
        if args.flat_gates:
            assert torch.equal(srn.gate, torch.ones_like(srn.gate))
        if args.sites == 1 and args.emission:
            # With a single site the latent prior must cancel identically.
            direct = (srn.features(tx) @ srn.gate.log()+srn.b.log()).log_softmax(-1)
            torch.testing.assert_close(srn(tx), direct, atol=1e-5, rtol=1e-5)
        diagnostics(srn, val, bos, token_bytes)
        if depth_fit:
            compare(srn,val,bos,token_bytes,stage)
            if args.loop!="depth":
                if hasattr(srn,"accept"):
                    saved = srn.accept.clone()
                    srn.accept.fill_(.5)
                    print("neutral tilt BPB",evaluate_bpb(srn,samples,len(samples),token_bytes))
                srn.alpha = 1.
                print("no residual BPB",evaluate_bpb(srn,samples,len(samples),token_bytes))
                srn.alpha = .125
                if hasattr(srn,"accept"):
                    srn.accept.copy_(saved)
        if args.loop=="query" or depth_fit:
            from scripts.srn_query_checks import diagnostics as query_diagnostics
            query_diagnostics(srn,val,bos,token_bytes)
        elif args.loop:
            from scripts.srn_loop_checks import diagnostics as loop_diagnostics
            loop_diagnostics(srn,avg,val,bos,token_bytes)
        if args.retain:
            from scripts.srn_remote import evaluate
            summarize(srn,avg,val,bos,token_bytes)
            evaluate(srn,val,bos,token_bytes)
        if args.dynamic:
            remote(srn,val,bos,token_bytes)


if __name__ == "__main__":
    main()
