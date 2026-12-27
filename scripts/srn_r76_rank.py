"""Frozen matched-prefix rank diagnostics, called by the guarded runner."""
from hashlib import sha256

import mlx.core as mx
import numpy as np
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.srn_repr import SELECTED, encode


def _verified(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def _states(gpt, params, x):
    captured = []
    hook = gpt.lm_head.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].float().clone()))
    try:
        gpt(x)
    finally:
        hook.remove()
    hidden, = captured
    assert hidden.shape == (32, 64, 32)
    states = {"gpt": hidden}
    ids = mx.array(np.ascontiguousarray(x.T.numpy(), dtype=np.int32))
    # The selected arm uses the token-indexed gate; no feature array needed.
    for name, raw in (("raw", True), ("projected", False)):
        sites = encode(params, ids, None, 16, SELECTED, hidden=raw)[-1]
        assert sites.shape == (64, 32, 16, 32)
        sites = torch.from_numpy(np.array(sites)).transpose(0, 1)
        states[name] = sites.mean(2)
        states[name + "_sites"] = sites
    return states


def _rank(z):
    w = torch.linalg.eigvalsh(z.T @ z).flip(0).clamp_min(0)
    if w.sum() == 0:
        return 0., 0
    w /= w.sum()
    return (round(torch.exp(-torch.special.xlogy(w, w).sum()).item(), 3),
            int((w.cumsum(0) < .99).sum()) + 1)


def _metrics(h, x):
    z = h.flatten(0, 1).double()
    z -= z.mean(0)
    ids, group, counts = x.flatten().unique(return_inverse=True, return_counts=True)
    means = z.new_zeros(len(ids), z.size(1)).index_add_(0, group, z) / counts[:, None]
    residual = z - means[group]
    return dict(rank=_rank(z), within_rank=_rank(residual),
                within_fraction=float(residual.square().sum() / z.square().sum()))


@torch.inference_mode()
def audit(data, val):
    assert val.shape == (1620, 64) and val.dtype in (torch.int16, torch.int32, torch.int64)
    assert 0 <= val.min() and val.max() < 1024 and SELECTED == "em"
    gpath = _verified(data / "r59climb/gpt.pt",
                      "e419709aa95ed5f42a551682c063bd32ef2c584ccce5d906d39429e4a960b14c")
    spath = _verified(data / "r75full/em-final.npz",
                      "0d49da1c02262b074669f42adc3c9a9a3bf315a274d5eedb5660eb45c5a8ee87")
    for folder in (gpath.parent, spath.parent):
        _verified(folder / "bpe.json",
                  "00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0")
    gpt = GPT(GPTConfig(sequence_len=64, vocab_size=1024, n_layer=2, n_embd=32,
                        n_head=1, n_kv_head=1, window_pattern="L"), pad_vocab_size_to=1)
    gpt.load_state_dict(torch.load(gpath, map_location="cpu", weights_only=True), strict=True)
    gpt.eval().requires_grad_(False)
    params = mx.load(str(spath))
    x = val[:32].cpu().long().roll(1, 1)
    x[:, 0] = 1015
    states = _states(gpt, params, x)
    for cut in (1, 16, 33, 63):
        changed = x.clone()
        changed[:, cut:] = (changed[:, cut:] + 1) % 1015
        probe = _states(gpt, params, changed)
        for name, h in states.items():
            assert torch.isfinite(h).all() and torch.isfinite(probe[name]).all()
            torch.testing.assert_close(h[:, :cut], probe[name][:, :cut], atol=1e-5, rtol=1e-5)
            assert (h[:, cut:] - probe[name][:, cut:]).abs().max() > 1e-5
    print("PASS R76 checkpoint and vocabulary hashes, suffix interventions", flush=True)
    results = {}
    for name, h in states.items():
        if h.ndim == 4:
            sites = h.flatten(0, 2).double()
            results[name] = dict(rank=_rank(sites - sites.mean(0)))
        else:
            results[name] = _metrics(h, x)
        print("R76", name, results[name], flush=True)
    return results
