# R84 — two-state paths through tied exits

For each token independently, traverse the [R83 exits](SRN-r83-exits.md)
in depth order. Reset at the first exit. Let `T_r[i,j]` be a row softmax
over stay/flip destinations from state `i`, computed by shared weights
from causal features through round `r` at this row. With initial row
distribution `p_1`, propagate `p_r = p_{r−1} T_r`. This sums all paths
with weights `p_1[s_1] ∏_{r=2}^D T_r[s_{r−1},s_r]` in linear depth.
Keep transport local to the readout; preserve R83's residual stream,
history and KV commit. Never use targets, later rows or unexecuted exits.

## Identity at initialization

The flip probability is `f_r = p_{r−1}[0] T_r[0,1] + p_{r−1}[1] T_r[1,0]`.
Uniform transport gives `f_r = 1/2` for **any** incoming distribution,
but replaces that distribution with `(1/2,1/2)`. Preserve the initial
mixture explicitly. For example, given baseline exit weights `a` on
executed rounds, use `w = softmax(log a + δ)` on their positive support,
with `δ_1 = 0`, `δ_r = β (f_r − 1/2)`. Zero transition logits and fixed
nonzero `β` recover `w = a` while allowing a gradient through the flip.
Keep the baseline pooling operation unchanged: mixing probabilities and
averaging logits differ. R83's weighted training losses alone define
neither inference mixture.

## What the state retains

Endpoint mass suffices for future transitions conditional on the observed
exit features if paths ending in the same state have identical continuation
laws. For prediction, the analogous assumption is that earlier path details
add no target information given the endpoint and retained features. This
is a modeling assumption. The example readout also retains edge statistics:
compute each flip before discarding the incoming mass.

Uniform starting mass stays uniform under both always-stay and always-flip.
Even all endpoint marginals therefore cannot recover the transitions.
Stored kernels and the initial law reconstruct the model's path distribution;
they cannot identify a unique realized trajectory or a causal explanation
of the prediction. Expected flip counts also discard order.

## Proposed checks (unrun)

- Enumerate all paths at depths 1–4; compare mass, flips, pooled output
  and gradients with the recurrence. Include asymmetric and deterministic
  kernels, normalized weights, and the single-exit case.
- Verify uniform-logit parity with the initial mixture for skewed priors;
  perturb one flip logit with distinct exit predictions to check sensitivity.
- Change labels and future inputs independently; compare prefix kernels,
  weights and predictions. Check token resets, state-label swap symmetry
  and unchanged committed KV at matched depths.
