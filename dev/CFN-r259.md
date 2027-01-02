# CFN against Gemma 4 Mini: content and signed phase reads

The baseline is the local `Gemma4Compare` text decoder trained from
scratch. Compare the last update at 785,104 trainable FP32 scalars, seed
107, 48,000 batches of 32 × 64, BPE1024, identical ClimbMix shard 0
stream. Use the historical 103,680-token shard 6542 development split.
The reference is 1.832233657 BPB. The stretch goal is ≤1.8.

## R259

Starting with the exact R233 parameter layout and initialization, form
two read kernels per head from the same projections. If S is the
selectively decayed signed phase kernel and N is row RMS normalization
with epsilon 1e-5, compute

    H = [S + 0.5 softmax_causal(N(Q) N(K)^T)] V.

The extra term uses the raw projections before the phase branch applies
its softmax and sigmoid. With 12 channels per head its raw logits are
bounded by ±12 by Cauchy–Schwarz. Its positive weights sum to 0.5,
allowing a selective content read even if different phases cancel.
The signed term, local neural seven-gram, and causal posterior filter
remain active. This is a hybrid with attention; the added read requires
access to earlier keys and values. The implementation uses one final
value contraction, and the reference independently loops over prefixes.

Before fitting, compare the direct recurrence, scan, gradients, shifted
loss, weight intervention and causal cuts. After reload, require exact
CFNL2 round trip of both weights and validation probabilities, verify
the two frozen baselines and compare paired 36-window blocks. The
bootstrap covers variation across blocks, conditional on these runs.

Time a batch of one on seven rotating prompts, 24 greedy tokens each,
four warmup rounds and 60 alternating pairs. Both use the complete
64-position recomputation, no KV cache, compiled MLX, unrestricted
argmax and final host transfer. Check every continuation by replay and
the first prediction against a cropped prefix. Timing variability does
not include retraining or hardware differences. Report RSS and MLX peak
allocations separately on unified memory; the training workers differ
in their imports and optimizer implementations.

The separate cache benchmark uses 16-position tiles for both models.
Gemma keeps normalized V and rotated K, with at most 15 previous positions
read by a local tile. CFN keeps earlier Field projections, lag inputs,
mixture probabilities and logits; a Metal kernel computes the phase
prefix. Neither method is a one-row incremental decoder. Require a full
validation-distribution comparison (max TV below 1e-4), count top-1
changes and verify the generated tokens against each model's uncached
predictions. The extra program excludes prompt encoding and includes
prefill within each generation call.

## R259 results and R260 cached comparison

Training took 813.075 s (120,904 targets/s), with sampled RSS 118.4 MiB
and MLX peak 385.68 MiB. The reference used 1,236.28 s, 79,516 targets/s,
357.5 MiB and 482.0 MiB. Final NPZ SHA-256:
`52e3bd48e239ef1f588ebeff179d9b0fe5e704667413736856b25744401cf250`.
The 2,634,598-byte CFNL2 archive restored every weight and all 106,168,320
validation probabilities bitwise. BPB was 1.852216980. Differences:

| Control | R259 minus control | 95% paired interval | Blocks won / 45 |
|---|---:|---:|---:|
| Gemma | +0.019983 | +0.016138 to +0.023750 | 3 |
| R233 | +0.006643 | +0.002347 to +0.011584 | 15 |
| R224 | −0.003623 | −0.007029 to +0.000070 | 29 |

| Generation | Gemma tok/s | R259 tok/s | Median paired ratio (95%) |
|---|---:|---:|---:|
| Full | 1191.29 | 1577.72 | 1.317 (1.305–1.350) |
| Tiled | 1244.36 | 1977.54 | 1.590 (1.569–1.613) |

Both timings favored CFN in 60/60 pairs. Both passed greedy replay.
Cached max TV was 2.865e-6 for Gemma and 3.766e-6 for CFN, with 0 and 3
top-1 changes respectively. A second guarded run reproduced the three
changes (largest probability margin 2.236e-7) and a 1.584 ratio.
Use R233 as the quality baseline going forward.

## R261 screen and R262 training

For a residual vector d use 0.35 d / sqrt(mean(d²) + 1e-5). Its RMS
is at most 0.35, which limits each branch's contribution to the hidden
state. This gives no bound on the optimizer step. Apply it to the four
FFN outputs and each of the three sums of lag and phase projections.
All arms started from identical R233 weights. After 4,096 updates the
next 128 shard-0 batches gave NLL 4.097876 for R233, 4.054684 for all
seven branches (111 wins), 4.140601 for phase projection alone (14).
R262 starts fresh from the R233 initialization with all seven normalized.
