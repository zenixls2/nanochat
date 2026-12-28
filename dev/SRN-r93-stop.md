# R93: cumulative sensitivity and when to stop

[R92](SRN-r92.md) reports a median largest singular value of 27.99
and a median smallest of 0.0295 at depth four. These summarize different
order statistics across examples. Their quotient need not be the median
condition number. Neither statistic tells us how much the next read would
change the prediction. Separate a budget for sensitivity from a tolerance
for skipping computation.

## Propagate the derivative of the actual computation

Use the R92 conditional experiment: hold earlier tokens and incoming bank
fixed, perturb the last token's initial 32 hidden and four memory coordinates
independently, and use the same initial RMS units at every depth. Write
`x_i = (h_i,m_i)` in these units. Let `a = A(x_0)` collect first-read
keys and values reused later. Absorb their creation into the first map.
For later reads `x_i = f_i(x_{i−1},a)` define

    S_0 = I,   S_1 = Df_1,   B = DA
    J_i = ∂₁f_i,   U_i = ∂₂f_i
    S_i = J_i S_{i−1} + U_i B
        = J_i … J_2 S_1 + Σ_{k=2}^i (J_i … J_{k+1}) U_k B.

Empty products are identities. Include each live path once. For other
cache schedules carry derivatives of every updated slot alongside S.
The [local blocks](SRN-r92-stability.md) must include both packed write
branches and attention feedback. A fixed-cache product misses the sum;
its error in spectral norm is at most the sum of the norms of those terms.

For an orthogonal skip `O_i = diag(R_i,I₄)` in the chosen units, let
`δ_i ≥ ‖J_i − O_i‖₂` and `b_i ≥ ‖U_i B‖₂`. Initialize `L_0 = H_0 = 1`
and use `b_1 = 0` with the total first derivative. Triangle and reverse
triangle inequalities on every unit input give

    H_i = (1 + δ_i) H_{i−1} + b_i
    L_i = max(0, (1 − δ_i) L_{i−1} − b_i)
    L_i ≤ σ_min(S_i) ≤ σ_max(S_i) ≤ H_i.

If scaling breaks orthogonality, substitute the skip's extreme singular
values for the corresponding ones. With no reuse terms and `δ_i ≤ d < 1`,
four reads give `[(1−d)^4,(1+d)^4]`. Thus for a desired interval
`[l,h]`, `0 < l ≤ 1 ≤ h`, a sufficient uniform cap is
`d ≤ min(1−l^(1/4), h^(1/4)−1)`. With reuse, given positive `L_prev`,
the next cap becomes

    min((h − b_i)/H_prev − 1, 1 − (l + b_i)/L_prev).

A negative cap means this certificate fails. Actual terms may cancel.
Scaling only λ leaves the memory rows active; scaling both innovations
by a fixed factor scales their derivative contributions together. A
state-dependent factor adds an outer product of innovation and factor
gradient. A hard threshold can introduce a discontinuity at the boundary.
Bounds along one trajectory describe infinitesimal changes; finite edits
require uniform control along the intervening input segment.

## Two stopping decisions

**Depth budget.** Predeclare `l,h` and check every prefix. If a prospective
read cannot be certified, retain the last certified state or flag the
example for a separate fallback. Computing the candidate derivative and
then rejecting the read already pays for that read. Power iteration gives
a lower estimate of the maximum gain; random directions can miss both
extremes. Use these as diagnostics only. A budget stop gives no guarantee
of agreement with the full model.

**Prediction agreement.** Let `z_i` be available exit logits and `z_D`
the exact reference logits at maximum depth, including fusion. Suppose
`‖z_D − z_i‖∞ ≤ E_i`. A top-two gap strictly above `2E_i` preserves
the greedy choice; any token's change in negative log likelihood is at
most `2E_i` nats by the infinity-norm Lipschitz bound on log-sum-exp.
For a common state-only head with Lipschitz constant K from Euclidean
state to maximum logit norm, one sufficient bound is

    E_i = K Σ_{j=i+1}^D r_j,    r_j ≥ ‖x_j − x_{j−1}‖₂.

Include rotation displacement in `r_j`: even a pure isometry can move
a state by twice its norm. A last observed step of size r implies a tail
bound `K r q(1−q^(D−i))/(1−q)` only if successive step sizes shrink by
at least the factor stipulated by `r_next ≤ q r_prev`, `0 ≤ q < 1`,
throughout the remaining horizon. Changing centers, evidence or maps can
invalidate that assumption even for individually contractive maps.

R92 retains depth/site mass. For a normalized weighted mean of features,
if the partial mean uses exactly the final relative weights on retained
sites, omitted mass is at most p and every feature norm is at most M,
the final mean moves by at most `2Mp`: it mixes the retained mean with
the omitted mean. Multiply by the downstream head bound and add any
other changing paths. Recomputed relative weights or a different exit
head require separate error terms. Without a verified tail bound,
default to full depth for agreement. Even exact greedy agreement at one
token leaves future bank contents and sampling probabilities unchecked.

For an R93 evaluation, report budget failures, certified agreements and
full-depth fallbacks separately, alongside actual compute including
checks. Keep the fixed-depth reference and thresholds frozen before
held-out evaluation. This is a theoretical proposal; no tests or new
measurements were run.
