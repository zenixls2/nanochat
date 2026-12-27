# R76 speed candidates for selected `em`

Static review of `nanochat/srn_repr.py` and `srn_backprop.py`. No runs,
tests or integrity checks performed. These are algebraic equivalences in
real arithmetic; FP32 rounding, compiled graph reuse and timings need
verification. Keep R75 parameters, Adam, depth draws and fused filter fixed.

## Training: try in this order

1. **Pool before the output projection** (`encode`, lines 86–89). For
   `em`, only the gate consumes the projected sites in the objective:

   ```python
   pooled = rms(h).mean(-2)
   gate = gate + (pooled @ p["out"]) @ p["E"].T
   ```

   At 64 × 32 tokens this reduces the 32 × 32 output projection from
   33,554,432 to 2,097,152 multiply-adds forward. Keep RMS per site.
   Preserve `encode`'s site-level return for diagnostics via a separate
   fast path or lazy unused branch. The tied vocabulary projection still
   costs 67,108,864 multiply-adds; flatten to `(2048,32)` for a single
   GEMM if MLX does not already collapse leading axes. Avoid forming
   `out @ E.T` first: that product changes every update and is larger.

2. **Hoist shared memory work** (`retrieve`, lines 40–51). When depth
   is positive, compute `kv = rms(e) @ p["memory"][:,8:]` once, split
   8 keys and 32 values, transpose to batch-major and reuse both reads.
   Share sigmoid keys, lag masks and gathered position bias. Keep the
   query projection inside each refresh; only the initial query permits
   `rms(e + p["site"].mean(0))`. Preserve the shared parameter and
   gradients from both uses. At two refreshes this replaces two nominal
   32 × 48 projections by one 32 × 40, subject to compiler reuse and
   slice layout. Skip all memory work at depth zero.

3. **Use one value product per refresh.** With `L` the masked local
   softmax and `old` the masked positive scores, use

   ```python
   W = L + old / (old.sum(-1, keepdims=True) + 1e-6)
   read = ((W @ v) @ p["read"]).transpose(1, 0, 2)
   ```

   This removes one `(32,64,64) @ (32,64,32)` product per refresh,
   trading for elementwise work over 64 columns. Preserve lag 0–15
   locally and lag ≥16 remotely, including the zero remote rows.
   Never softmax the combined weights. At length 64 compare against
   dense masked products before implementing sliding gathers or a
   prefix scan with 8 × 32 outer products per token.

4. **Simplify first read construction** (`read_kernels`, fast branch).
   `softmax(log(Q))` and `softmax(log(V[x]))` equal the normalized
   tables `Q` and `V[x]`. For refresh two, add offsets directly to
   `p["query"]` and `p["value"][x]` before row softmax: the removed
   log normalizers are row constants. Keep `K.T[prev]` normalized
   over its original vocabulary axis. Specialize locally to avoid
   changing earlier trainers. Retain the nonlinear bank `tanh` before
   pooling. Do not count unused `weights()` outputs as GPU savings
   without checking MLX lazy evaluation.

## Prediction: avoid the site-by-vocabulary tensor

`predict` currently builds 16 vocabulary rows per token, then multiplies
by a dense read product. For `em`, compute `b`, `g`, `z` as in `emission`.
For all but the final step use observed `x[1:]` to select normalized
likelihoods at `[:-1]`, then apply existing `transport(..., "cap")` to
these vectors with correspondingly sliced kernels. Use them solely to
advance the same 80-state prior. For each requested output, sum the
prior over controllers to obtain row `a`, then compute

```
c = a @ P1 @ P2^(d-1)
prob = g * ((c / z) @ b)
```

Use `c=a` at depth zero and only P1 at depth one. Apply powers by
squaring, or reuse transposed powers for row products. For all outputs,
stack priors first and batch the row products and vocabulary GEMM.
For `next_token`, project only the final prior; a BOS-only input skips
all updates. This avoids the 128 MiB FP32 emission tensor at 64 × 32
and the per-token 16 × 16 by 16 × 1024 multiply. The denominator stays
indexed by endpoint. Each returned row depends only on its own prefix.
Keep the current full oracle independent for comparison.

## Acceptance criteria

Before scoring, extend guarded integrity coverage to each new path.
Compare against unchanged R75 at depths 0, 1, 2 and 16 on initialized
and trained weights (initial `out` is zero and can hide errors). Check
loss, all gradients, Adam moments, full probabilities, normalization,
suffix invariance and final-row replay, especially lengths 1, 16, 17
and 64. Report FP32 differences, paired warm targets/s, compilation
time and peak memory separately. Training already uses vector emission
selection and binary powers in `transport`; prediction savings should
be measured separately from training throughput.
