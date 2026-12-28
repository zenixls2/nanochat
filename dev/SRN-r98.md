# R98: separate routing and content

Keep the R97 plain entry cache, causal mask and readout. Remove both
additive belief injections. For head g let M_g = exp(tanh(theta_g))
entrywise. Given current row b and key belief c, multiply the usual
unnormalized attention by b M_g cᵀ. Evaluate this factor as
`1 + b (M_g - 1) cᵀ`, exactly one at theta=0. Each factor is between
exp(-1) and exp(1) in real arithmetic. Thus the interaction changes any
pair's log attention odds by at most two per layer. This bounds neither
the whole recurrent Jacobian nor the eventual BPB.

Within the chunk, c is the incoming four-state belief. Only the final
attention's K,V survive each boundary. Decode a fresh c=softmax(norm(K)W)
from the concatenated rotated key; never persist b or a separate table.
Reuse this feature across the five reads. Its semantics can differ from
the belief at write time. Update b by the R97 transition from r,o after
each read except the last (no consumer). Keep all four masses. The
first-order Metal backward uses dL/ds = w*(g-sum(w*g)), dL/du =
(dL/ds)/(1+u), with u=b(M-1)cᵀ. MLX differentiates its contractions
and the relative position bias. At zero theta only theta can get a
nonzero gradient among routing parameters; test both the neutral and
perturbed cases with nonzero output projections.

Budget: 128 initial, 128 cache decoder, 240 transition factors, 16
transition biases, 64 compatibility logits. This replaces six tied
FFN units, so neutrality compares to width 322 with the same weights,
not an identical function to the wider 328 control. Preselect this
single architecture for full training irrespective of its early rank.

See the [Jacobian](SRN-r98-jacobian.md) with effective logits
`theta_eff=tanh(theta)` (multiply raw gradients by `1-theta_eff²`).
The [single-read variant](SRN-r98-cache.md) is a separate proposal;
the experiment uses all five reads and retains the rotation in K.
Only learned language likelihood supplies supervision.

## Diagnostics

Compare against the existing R97 plain checkpoint and intervene on
one frozen R98 checkpoint: zero compatibility, project incoming states
and decoded keys to products of their binary marginals, or replace
historical key beliefs by the uniform law. Compare paired validation
loss on 45 contiguous blocks of 36 sequences with byte weighting. Report
within-belief mutual information E[KL(b || b_A b_B)] on the first 32
sequences in bits, separately from predictive loss changes. A nonzero
value need not mean the model reads the correlation. Keep the old R87
development probes separate from held-out language loss.

## Full run

48,000 FP32 Adam updates × 2,048 targets, ClimbMix shard 0, 122,775
scalars. From 3.957146 to 2.136146 BPB on reused shard 6542 (262,007
bytes). Training intervals 822.24 s, 119.6k targets/s, sampled peak RSS
533 MiB. Reloaded `r98full/exits.npz` SHA-256
`5a89df29bcc24e315e1ab8b626fa8e0e2ad89c8127d11f0388237779efe2c5f6`.

|condition|BPB|difference vs R98, paired 95% interval|choice hits / 2048|
|---|---:|---|---:|
|R98|2.136146|reference|493|
|separately trained R97 plain|2.122235|−.013911 [−.018686,−.009413]|535|
|neutral compatibility|2.175226|+.039080 [.035785,.042736]|491|
|product marginals|2.136167|+.000022 [−.000048,.000089]|496|
|uniform historical beliefs|2.139123|+.002978 [.002359,.003598]|488|

The trained model relies on routing but dependence between the binary
states has no resolved incremental effect here. Mean within-belief MI
in bits before stem and tied reads: .01619, .03226, .05196, .05732,
.00559. One sample does not establish depth collapse. All unrestricted
and strict group counts were zero. Guarded checks covered causality,
normalization, gradients, Metal/reference agreement, scoring and replay.
Frozen interventions do not estimate retrained architectures. The
intervals cover validation block variation only, not initialization.
