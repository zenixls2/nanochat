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
