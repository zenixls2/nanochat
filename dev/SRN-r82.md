# R82 — shortening the serial part of LastKV training

Consider the R81 `reusekv` graph, with chunk c and final attention L.
Let U_c be its input and (Q_c,K_c,V_c) = RMS(U_c) W. Every path from
this layer to a future chunk's stem passes through K_c,V_c. Neither
the attention output nor the final SwiGLU lies on such a path. Therefore:

1. Evaluate the embedding, lag and stem projection for every chunk together.
2. For each chunk evaluate only the layers before L, then produce its final
   QKV. Publish only the completed chunk's KV; keep the adjacent blend.
3. In layer L the adjacent blend is the identity. Concatenate U and QKV
   in time order. All final attention rows now see precisely their original
   causal keys. Batch the final FFN across the full sequence.

This is a topological reorder, including the full derivative through K,V.
For C chunks and L layers, the serial chain needs C(L−1) FFNs and one
batched tail instead of CL serial FFNs. It does **not** remove those FLOPs.
Per-layer residuals, normalization and attention are nonlinear, so simply
raising a single transition matrix to a power is invalid.

Within each attention row, let S be the local softmax weights, R the
masked sigmoid-kernel scores. Replace two value contractions with
`(S + R/(row_sum(R)+eps)) V`. For the first 48 positions the long R
is identically zero. Share the final layer's QK scores and sigmoid kernel
between the two windows. Delay no labels and use no detached state.

## Guarded M3 comparisons

`srn_lastkv_fast.py` uses fused MLX RMSNorm, depth-specific compiled loss,
gradient and Adam graphs, and one pending scalar loss (`mx.async_eval`).
Steps still consume the preceding step's updated parameters. See also the
[attention algebra](SRN-r82-algebra.md); the long-context prefix scan there
is an alternative, not part of this implementation.

`r82screen`, 1024 steps from identical initial parameters (additional zero
logit for damped), one seed, 32×64, 2,097,152 training targets per arm.
BPB uses the original sequential evaluation graph in log space. Rates
exclude the first 64 updates; elapsed training includes compilation.

| Arm | seconds | warm tok/s | D1 | D2 | D3 | D4 | D5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | 14.91 | 141115 | 2.59606 | 2.57336 | 2.56790 | 2.57023 | 2.57675 |
| Reordered | 14.45 | 163561 | 2.59616 | 2.57346 | 2.56800 | 2.57034 | 2.57687 |
| Depth mixture | 12.83 | 164163 | 2.59411 | 2.58083 | 2.57715 | 2.57792 | 2.58121 |
| Mixture + damped | 13.47 | 163236 | 2.58795 | 2.58073 | 2.58081 | 2.58089 | 2.58101 |

The reordered fixed-depth run gains 15.9% warm throughput but only 3.1%
elapsed time in this short run. Not bitwise equal: arithmetic order changes.
The fixture checks logits, routes, causal suffix edits, gradient tensors and
one Adam update against the original graph. The weights-only guard, split
hashes and checkpoint checks also passed. Peak worker RSS 539 MiB.

Mixture weights for D=1..4 were (1,2,10,3)/16 per batch. Damping applies
`h + sigmoid(step) (F(h)-h)` for iterations ≥3. The coefficient shrank to
0.052, largely suppressing late updates. Neither mixture improved the
short screen's D3. Do not optimize just the difference D4−D3.

## Late curriculum

`r82late` keeps the undamped model at D3 for the first 24576 steps, then
ramps linearly for 8192 steps to probabilities (.01,.05,.54,.40).
One depth per batch makes the parameter gradient an unbiased estimator
of the current weighted loss gradient at fixed weights. No comparisons
across depths are used for the update. The predetermined seed yields
217/986/39344/7850 batches, so the cost includes more average rounds than
R81. Checkpoints are evaluated at all D1–5, with D5 out of training range.
At the start of the ramp D3/D4 were 2.197205/2.240743 BPB.

Full run: 99,117,056 targets in 612.68 training seconds, 161,782 warm
tok/s, 537.5 MiB sampled RSS. `r82late/late.npz` SHA-256
`898e3f0587e8f7a54c4197b136b410f4486c5ff7fab0a8fd2683505272f7de7d`.
Reload parity passed. D1–5: 2.246783 / 2.130480 / 2.115490 / 2.116443 /
2.124187 BPB. D4−D3 fell from R81's 0.048293 to 0.000953 (98.0%
smaller), but D3 is 0.005450 worse and D5 still degrades. Prefer the
preserved R81 checkpoint for fixed D3 and R82 for variable depth.
Elapsed training time fell 18.5% vs R81; the full comparison changes
the schedule too. One run on reused validation, no statistical or
reasoning claim.
