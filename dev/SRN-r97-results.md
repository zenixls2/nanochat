# R97: one history, four-state feedback

See [joint dynamics](SRN-r97-joint.md), [roundoff](SRN-r97-stability.md)
and [proposed independent probes](SRN-r97-probes.md). `srn_jointkv.py`
uses R96's two-softmax output; the state influences both heads through
attention and the residual. The four-state transition has rank-three
input **logit modulation**, plus a learned 4×4 bias. Its 576 additional
parameters are paid for by reducing the tied FFN width from 328 to 322.
All models have 122,775 scalars. Four 16-token chunks retain a single
32+32 FP32 pair per historical position (256 bytes, vs 1,280 for five
equal-width unshared cache slots). This counts persistent KV only;
training retains intermediate activations. Current positions use the
current layer's causal KV. No historical per-layer blend or lagged embedding.

## First 512 updates

Identical ClimbMix batches, random starts with the same initial BPB
3.957146, 1,048,576 labels per arm. Warm throughput excludes 64 steps.

|history and update|validation BPB|tokens/s|
|---|---:|---:|
|entry without joint state|2.899930|168570|
|entry with joint state|2.891581|127115|
|exit reprojection with joint state|2.885621|124350|
|recoverable exit, raw V=h|3.101897|124420|
|entry, project to product after each update|2.888145|117234|

Entry stores the KV used by the final attention; exit reuses its
projections on the final output. Recover stores an unnormalized residual
as V, changing the attention interface. FP32 reconstruction max absolute
belief error was 1.17e-6 or less on the random fixture. Recovery alone
does not imply effective attention. The product control preserves each
updated marginal but discards their correlation including at initialization.
No independence constraint is imposed on the logits of T itself.

We selected exit for full training by screen BPB. Guarded checks included
causality, cross-chunk gradients, normalized outputs, reference loss and
gradient comparison, and explicit summation over 4^6 paths on one token
for the three joint arms. Validation data is reused, not an independent test.
R87's old unrestricted diagnostic compared vocabulary IDs with indices 0–3;
withdraw those hit totals. The four-choice scoring used the right indices.

## Full training and frozen interventions

From random initialization, 48,000 updates × 2,048 labels on ClimbMix
shard 0, FP32 Adam. Reused shard 6542, 103,680 tokens, 262,007 bytes.

|model|1,024 BPB|8,192 BPB|48,000 BPB|training seconds|peak sampled RSS MiB|
|---|---:|---:|---:|---:|---:|
|strict entry, no belief|2.636585|2.335725|2.122235|560.57|522.1|
|joint exit|2.634294|2.617250|2.415057|782.99|532.2|

The early ranking reverses. R96 LT (same widths as plain, per-layer
history) scored 2.101276. The joint exit gap vs LT is +0.313782 BPB,
95% paired block bootstrap [0.299471, 0.328236] across 45 contiguous
blocks of 36 sequences. By chunk: +0.274907, +0.327903, +0.328123,
+0.324017. Even the initial chunk lost quality, though history can
still affect training gradients. The plain control costs +0.020959 BPB
vs LT. Plain and joint exit also differ in write position and FFN width;
this does not identify the independent effect of belief training.

With joint exit weights frozen, switching to entry adds +0.003950 BPB
[0.003160, 0.004771]; forcing independence while keeping exit adds
+0.005603 [0.004827, 0.006403]. Both effects are local to this checkpoint.
R87 development graphs: exit, entry and independent exit respectively
515, 516 and 515 / 2,048 four-choice hits, zero strict groups out of 512
and zero unrestricted hits. Checked token-ID mapping, padding and causal
invariance. No new task-trained or independent reasoning test.
Intervals describe validation sampling, not training seed variation.

Checkpoints (SHA-256): `r97plain/exits.npz`
`003bb39e83a9ddea0773a834372c62f9173e2abba7bad99332e54ac8a7669aa8`;
`r97exit/exits.npz`
`f515e4a73a55823fbac5f9dcb5bbb2ba0f30698fdb750d3261930340626f4d05`.
