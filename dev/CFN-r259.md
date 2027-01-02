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
