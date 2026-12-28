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
