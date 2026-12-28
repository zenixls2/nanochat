# R95: fusion backward and dispatch

Static review of `nanochat/srn_fusion.py:7–63`. No tests, integrity checks or profiling were run. Dispatch savings are hypotheses.

## Reverse pass

Fix one sequence, token and branch. Depth $i$ ranges over four refinements; products of vectors are elementwise. With gain $g$:

$$
m=\sum_i a_i,\quad d=\max(m,10^{-30}),\quad w_i=a_i/d,\quad
t_i=w_i v_i,\quad h=\sum_i t_i,\quad P=h^2-\sum_i t_i^2.
$$

The outputs are $f=h+gP$ and **unclamped** $m$. Let $b=\partial L/\partial f$ and $s$ be the incoming adjoint of the mass output. Since each pair containing $t_i$ contributes twice, define

$$
q_i=b\odot[1+2g(h-t_i)],\qquad c_i=\langle q_i,v_i\rangle.
$$

Differentiating the shared denominator gives

$$
\bar v_i=w_i q_i,\qquad
\bar a_i=s+\frac{c_i-d'(m)\sum_j w_j c_j}{d},\qquad
\bar g=\langle b,P\rangle.
$$

Sum $\bar g$ across all rows for a trainable scalar. The likelihood supplies $s=-p_{\rm branch}(y)/(N\sum_k m_k p_k(y))$ for $N$ targets. Omitting it loses router gradients. Above the floor, $\sum_i a_i(\bar a_i-s)=0$ by scale invariance. Below it, $d'=0$; at equality match MLX's maximum tie rule. A fused backward can reload $v,a,m$, save or recompute $h$, and reduce the four feature dot products without storing a pair tensor.

## Batch the head across time

Keep the 16-token recurrence, commits and evidence updates in order. Collect each depth's long, short and write inputs across chunks. For time-major IDs and targets $[T,B]$, the existing reads are batch-major: concatenate on their time axis to form $[4,B,T,H]$, or consistently pack rows in $(t,b)$ order with matching IDs and targets. Preserve per-chunk memory and trace ordering.

`prior` and `transport` couple depths within a token only. Run normalization, routing, write projection, fusion and both output projections once over the packed rows. For 64 tokens this replaces four head graphs with one; actual dispatch depends on MLX compilation and layout copies. Keep the two vocabulary softmaxes separate. Split before vocabulary projection if peak memory dominates; restore chunk order for loss accumulation and prediction layout.

## Numerical boundaries

- A zero-mass branch with all weights zero gives $f=0$ for finite inputs, yet its weight derivatives can scale as $1/d$. Keep the floor and reductions in FP32: FP16 rounds the floor to zero. An all-zero mixture still makes the log likelihood undefined.
- With one active depth, $P=0$ but inactive depths can have nonzero weight gradients. Near that limit, subtraction in $P$ and $h-t_i$ can lose precision. The explicit six-pair form is a four-depth reference; compare within tolerance.
- Include the write offset in each $v_i$ before fusion. Moving it past the quadratic drops cross terms. A write shared by both branches receives the sum of their vector adjoints.
