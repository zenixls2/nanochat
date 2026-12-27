# R80 — moving the mixture inside the network

Protocol before training. Keep R78 Mix and [R79's fused loss](SRN-r79.md)
as a from-scratch reference. Compare three interventions and their union:

* A: two rank-4 nonlinear residuals `d_i=tanh(h1 U_i) V_i` after the
  first causal block. Carry the two vectors separately into the output.
* E: branch 0 replaces the 48-position local read at block two with a
  12-position read. Both include older kernel memory. The common feedforward
  still uses the 48-position read. This is a residual correction only.
* C: propagate mass between layers. At layer one use `s_i=h1+d_i`,
  `a=softmax(h1 W)`, `e_i=sigmoid(s_i w)`, `r_i=a_i e_i/sum(a e)`.
  This is a posterior given an auxiliary acceptance event, computed only
  from shifted input. It is not a posterior conditioned on the target.
  Let `v_j=rms(h2+d_j+read_delta_j)` and `t` be the common output route
  logit. The two transition rows give `A_i0=sigmoid(t+s_i u_i)`,
  `A_i1=1-A_i0`. Output `sum_ij r_i A_ij softmax(g+v_j O_j E^T)`.
  Without C both rows are identical. Without A, use distinct acceptance
  vectors w_i so the observations still distinguish the states.

The four paths can be summed by destination since emissions there depend
on j and the common input alone. No pruning is needed. This preserves the
defined next-token law, not arbitrary path-specific continuous states.
Each observed prefix starts a new two-layer calculation. See
[bounds](SRN-r80-capacity.md) and [choice audit](SRN-r80-counterfactual.md).

Use the previous train split and 1024-step screen. Select the lowest BPB
internal variant for a full run; report even if worse than Mix. Keep the
original validation set for comparison and never select on CORE. Additional
seeds are short-run sensitivity checks, not confidence intervals for full
training. Preserve all existing checkpoints.
