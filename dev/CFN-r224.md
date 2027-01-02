# R216–R224: lossless R212 deployment

The source is the fixed [R215](CFN-r215.md) R212full checkpoint. The
acceptance criterion for deployment is equality of FP32 bit patterns,
including every vocabulary probability. No retraining, quantization,
teacher, candidate mask or prompt-specific code. Keep the original NPZ.

## Increasing numerical risk

| Trial | Change | Deployment rule |
|---|---|---|
| R223 | Joint CFNL2 archive | Preserve every sign and fraction bit. Restore the exponent by invertible byte arithmetic. |
| R217 | Precompute normalized embeddings and their Lag0 projection | Only for frozen weights. Rebuild both tables after any weight change. |
| R216 | Reuse FFN results for completed 16-token tiles | Recompute the current tile. Pad small down projections back to 64 rows to preserve the original reduction. |
| R218 | Reuse source projections and normalized history | Keep the full prefix sums and their original order. |
| R219 | Restrict field queries and output projection | Use 16 rows at a time with the causal mask offset by the starting position. A single-row field probe does not establish whole-model equivalence. |
| R222 | Reconstruct weights with Metal integer operations | Decode once. Exclude the experimental inline compressed GEMV because its FP32 reduction changes results. |
| R221 | Fuse SwiGLU and down projection | Exclude: different FP32 results even when both are close to FP64. |
| R220 | Recurrent fast weights | Exclude: sequential updates and phase rotations change rounding. |
| R224 | Combine accepted paths | Verify the archived checkpoint independently against the dense reference. |

CFNL2 subtracts each tensor's modal exponent modulo 256. It chooses the
smaller of a zlib stream of centered exponents and a stream of adjacent
pairs with 255 dictionary entries plus literal exceptions. CPU decoding
restores the exponent stream; Metal reassembles FP32 values. SHA-256
detects corruption. Use only trusted local checkpoints.

```python
from nanochat.cfn_exact import load, greedy
from scripts.srn_bpe import restore
from pathlib import Path

data = Path("../H22/r22")  # run from nanochat/
w = load(data / "r224audit/r212.cfnl2")
tok = restore(data / "r95full/bpe.json")
prefix = [1015] + tok.encode("The sky is")
ids = greedy(w, prefix, 24)
print(tok.decode(ids[len(prefix):]))
```

The cache is scoped to a single 64-token context. The two tables cost
768 KiB. Per sequence the four types of cached state occupy
`64 × (3 × (96 + 160) + 2 + 2 × 1024) × 4 = 721408` bytes, excluding
temporary allocations. Weights are resident FP32 after loading.
Throughput measures complete continuations including the first token and
final synchronization. Per-token host streaming and long contexts are
outside this test.

## Training scope

`scripts/cfn224.py` uses only the pinned training cache for gradient and
step measurements. It compares the split R212 parameter layout with flat
Adam moments, then times the complete GPU step including the backward pass.
The new loss adds the shared vocabulary bias inside the observed-token
Metal kernel, avoiding a separate 16 MiB biased logit array at 32 × 64.
It preserves the 32-lane reduction order. Its saved derivative supports
first-order training only. Labels enter only the shifted training loss.

Repeated embedding and gate scatter reductions can vary on the original
GPU path. The exact Adam check therefore feeds the same gradient to both
optimizers. Independent timing trajectories cannot certify identical
future checkpoints. No timing-run weights are exported.

## Guarded M3 results

`r224screen7.log` and `r224audit.log` each passed a fresh weights-only
preflight and the R212-specific checks. The screen rejected the single-row
field (5,059 differing values), recurrent update (128,573 differences,
maximum TV 1.349e-6), inline GEMV and fused FFN. The retained 16-row
implementation restores all 785,104 FP32 parameters exactly.

| File | Bytes |
|---|---:|
| R212full NPZ | 3,146,526 |
| R215 CFNL1 | 2,663,836 |
| R224 CFNL2 | 2,635,801 |

CFNL2 SHA-256 `39919d0e2566725aaa2740381f441a64089e74760271c4bdca7c9546c7f26f51`.
Warm load including tables: 4.437 ms median. The original NPZ SHA-256
remained `ffbeb12adbcc19a6bac8695e19e5849bfe62f243c9bfa6bc911576211a4b6ea8`.

On ClimbMix shard 6542 (103,680 positions, 262,007 bytes), each batch
size matched its own original dense path on all 106,168,320 probability
values. Batch 32 BPB 1.855840296524446; batch 1 BPB 1.8558402993135696.
No equivalence across batch shapes is assumed. Nine future cuts, four
weight interventions, eleven boundary prefixes and seven 24-token
continuations passed. Audit peak sampled RSS including reference: 422.1 MiB.

| Timed path | Before | After | Median paired speed ratio (95% bootstrap) | Wins |
|---|---:|---:|---:|---:|
| R215 → R224 greedy, tokens/s | 2155.77 | 2390.98 | 1.1082 [1.0853, 1.1357] | 56/60 |
| R212 Adam alone, ms/step | 1.7443 | 1.4517 | 1.1829 [1.1357, 1.2602] | 20/20 |
| R212 complete GPU step, ms/step | 12.7449 | 12.2914 | 1.0359 [1.0289, 1.0438] | 31/32 |

Ratios use paired observations, not the ratio of marginal medians.
The complete-step test alternated 36 pairs of 16 updates (first four
pairs excluded), with inputs prepared outside timing. The Metal loss,
logit and bias VJPs and non-scatter gradients matched bitwise in the
fixture. Even the original repeated gradient differed at 1,929 embedding
and 5,076 gate entries; these gradients were checked with tolerance.
Shared-gradient Adam weights and moments matched every eight steps for
192 updates. No 48,000-step training speed or reproducibility claim.
