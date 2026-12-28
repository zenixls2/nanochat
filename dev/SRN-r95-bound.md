# R95: What would certify a shortcut through R94?

R94 defines a finite four-refinement computation. Four steps suffice to
evaluate that definition. The code supplies no convergence guarantee and
no numerical certificate for stopping earlier. The following sufficient
conditions compare a proposed shortcut with the full model at identical
weights on a fixed token stream, in real arithmetic.

## What has to agree

In `srn_exits.layers`, index 0 initializes the representation. Indices
1–4 emit post-update hidden states, short-minus-long attention differences
and, for R94, updated memory scales. Each KV slot is formed **before** its
update. Depth 1 also appends to the fixed evidence bank. Depths 2–4 still
change queries, reads, hidden states and memory even with fixed evidence.

`srn_fusion.forward` always consumes all four emissions. The depth prior
has a 0.05 floor per depth; route transport depends on the hidden states.
For each route, let `a_i` be its joint depth weights, `m = sum a_i`,
`t_i = a_i v_i / max(m, 1e-30)` and `H = sum t_i`. Fusion returns
`H + 0.125 (H² - sum t_i²)` elementwise. Thus even identical repeated
values can contribute cross terms. Dropping depths or using the last
hidden state alone changes the computation.

`ds` controls `commit`, not the number of emissions. With full commits,
slot 4 becomes LastKV. The next chunk blends previous slots 0 and 1
with LastKV for its initial and first-refinement reads; subsequently
LastKV enters `old`. An early commit repeats the last available slot.
Even exact current logits would leave a future error if that slot differs.
Later depth-1 anchors can then differ too.

## A finite-horizon certificate

Use the maximum absolute entry norm on tensors and their concatenations.
Include all live data in the state: `old`, previous slots, embedding tail,
evidence, and within a chunk the hidden state, memory, slots and emissions
needed downstream. Align shapes by explicitly filling skipped outputs.
For each exact stage `F_j`, require:

1. A verified Lipschitz bound `L_j` on a domain containing both trajectories
   and the segments used for derivative bounds.
2. A certified defect `d_j >= ||approx_next - F_j(approx_current)||`.
   A skipped block may be one stage if its defect covers **every** output.

Starting with equal inputs, propagate `e_0 = 0`,
`e_{j+1} = L_j e_j + d_j`. The triangle inequality proves this bound by
induction. For example, if the last two refinements are replaced, their
additional error is at most `L_4 d_3 + d_4`. A small observed hidden
increment alone bounds neither defect. One way to certify a replacement
without executing it is interval enclosure of the omitted outputs over
the reachable input box. Reject the shortcut if the enclosure is too wide.

Equivalently, at chunk boundaries let `E_c` bound incoming cache error.
For exact cache transition and prediction maps with respective sensitivities
`A_c, B_c`, and local defects `s_c, b_c` at the approximate cache, use

```
E_{c+1} <= A_c E_c + s_c
prediction error at c <= B_c E_c + b_c
```

Here `E` can be taken as the actual error or set recursively to the
right-hand side. Continue through every remaining chunk until reset.
Copying `old` preserves errors, so assuming strict contraction of the
whole cache is generally unjustified. Finite products suffice.

For a concrete output metric, bound each route's log-mass error by `r`
and each logit error by `z` using the above propagation. Log-sum-exp is
1-Lipschitz in this norm, so log-softmax costs at most `2z`, and the
outer route log-sum-exp gives **at most `r + 2z` nats per token** for
any target. Sum token bounds and divide by scored bytes times `ln 2`
for BPB. This assumes the same prefixes; sampled continuations may diverge.

To instantiate the constants, bound parameters, activations and memory
on the chosen horizon, use induced operator norms and bounded derivatives
through normalization, attention, gates, writes, transport and fusion,
and prove positive route-mass lower bounds for the logarithms. The depth
floor alone does not provide a useful route floor. Include rounding,
underflow and kernel approximation errors in the defects for a machine
arithmetic claim. No such constants were measured or certified here.

## Training and exact alternatives

Forward closeness does not imply gradient closeness: a uniformly small
perturbation `ε sin(w/ε²)` can have derivative `1/ε`. Training would
also require bounds on parameter and state Jacobian differences, reverse
propagation through future cache uses, and optimizer state evolution for
multi-step claims. A discrete exit decision needs separate treatment at
switches. Detaching LastKV changes the gradient.

* Keep all four emissions and live commits. R94 already omits unused
  dynamic reads at fixed depths 2–4. With full commits and fixed evidence,
  intermediate KV slots 2 and 3 have no future reader; their query
  channels remain necessary. Preserve slots needed by shallower commits,
  diagnostics or other modes. A terminal cache can be omitted if unobserved.
* Stream fusion statistics `sum a`, `sum a v`, `sum (a v)²` per route,
  applying the common denominator at the end. This preserves the algebra;
  reassociation can change floating-point results.
* For training, checkpoint and recompute the same operations during
  backward, preserving cache dependencies. For exact inference, use a
  proposed replacement only with a proof of equality of all live outputs
  or fall back to full execution. A positive tolerance certifies an
  approximation, even when it preserves the greedy token.
