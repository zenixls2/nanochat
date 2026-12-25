# R61 G/H: Objective-checked Anderson acceleration for product emissions

Theory proposal. Use [R60's emission objective](SRN-factor-em.md) to
choose between a [GIS step](SRN-emission.md#r1314-generalized-em-with-a-closed-form-ascent-step)
and an extrapolation of recent GIS steps. The extrapolation can help when
co-active factors repeatedly compensate for one another. The ordinary step
sets the minimum acceptable gain.

## G. Fixed posterior and local curvature

Run the exact E-step once. Freeze the smoothed occupancies gamma, addresses
and nonnegative row multiplicities x for the entire inner solve. Group
identical activation vectors into patterns a, with W_a the sum of gamma
over their position/site pairs. Keep R60's observed counts C_jv separately.
In raw logits, define

    s_av = sum_j x_aj theta_jv             p_a = softmax(s_a)
    Q(theta) = <C,theta> - sum_a W_a logsumexp(s_a)
    M_jv = sum_a W_a x_aj p_av             g = C - M
    F_jv = sum_a W_a x_aj² p_av (1 - p_av).

F is the diagonal of the conditional Fisher information, equivalently
the diagonal of -Hessian(Q) in these coordinates. The square matters for
tied rows. The full matrix couples rows and tokens through categorical
covariances. In particular M alone is generally insufficient to recover F.

Let P subtract each row's vocabulary mean. Store all iterates in this
gauge, leave unused rows fixed, and use the same projection for proposals.
Row shifts cancel in Q. Additional null directions can remain: adding a
token vector to one row and subtracting it from another changes nothing
if the two always occur with equal multiplicity. Where feasible project
those directions out too, using the null space of the occupied design x.
This preserves all occupied probabilities but can change predictions for
unseen combinations; choose a consistent convention for those directions.

For fixed delta > 0 and L > 0 bounding every row sum of x, take

    u_jv = log((C_jv + delta)/(M_jv + delta)) / L
    T(theta) = P(theta + u)                 r = T(theta) - theta.

For a short pattern fill the missing mass up to L with a zero increment.
Jensen's inequality for exp followed by log z <= z - 1 gives

    Q(T(theta)) - Q(theta)
      >= sum_jv [C_jv u_jv - M_jv expm1(L u_jv)/L].

Each damped increment lies between zero and its scalar bound maximizer
(possibly infinite), hence the gain is strictly positive if C differs
from M at finite logits. Delta damps the step without changing Q. Near
moment matching, u is approximately g divided by L(M + delta). This
explains why GIS may move slowly along weakly identified directions.

## H. Anderson proposal and acceptance

Keep the last m+1 pairs (theta_i,T_i), including current k, from this
same fixed problem. Use the current diagonal for every residual in the
small least-squares problem:

    D = diag(F_k + epsilon)                         epsilon > 0
    minimize  ||sum_i b_i r_i||_D² + lambda ||b - e_k||²
    subject to sum_i b_i = 1                       lambda > 0
    A = P(sum_i b_i T_i)                           ||z||_D² = zᵀ D z.

Here e_k selects the current pair. Signed coefficients allow extrapolation.
F weights logit errors by local curvature; this diagonal approximation
ignores covariance and depends on the gauge. It supplies a metric for
mixing, with no claim that the residual norm predicts the true gain.
Use a regularized constrained solve and discard unstable coefficients.
With one pair the proposal equals GIS.

1. Evaluate Q at the ordinary candidate B = T_k. Stop at moment matching.
2. If history permits, evaluate Q(A). Accept A only if finite and
   Q(A) >= Q(B). Otherwise take B and restart history. An optional bounded
   search along B + t(A - B), 0 < t < 1, uses the same threshold.
3. Recompute moments at the accepted point before another step. Discard
   history whenever gamma, the design or the GIS map changes.

In floating point check B against the current Q too. If its gain is
unresolved, recompute in higher precision or retain the incumbent and
report a numerical stop. For small changes d, evaluate the difference as
`<C,d> - sum_a W_a log E_{p_a}[exp((x d)_av)]` using stable log-sum-exp
or log1p/expm1 near zero. Never accept a measured loss as convergence.

### Cost of checking a candidate

Cache C, W and address indices. Only the linear term and new partitions
are needed to compare proposals. No new forward/backward pass is needed.
For one site row and one row per context channel, let B_iv and D_cv here
denote exponentiated site logits and exponentiated summed context logits,
respectively. With W indexed by site i and context tuple c, form

    Z = B Dᵀ                     Q = <C,theta> - <W,log Z>
    R = W ./ Z                   S = W ./ (Z .* Z)
    M_site = B .* (R D)          H_site = B² .* (S D²)
    M_tuple = D .* (Rᵀ B)        H_tuple = D² .* (Sᵀ B²).

Squares are elementwise. H accumulates weighted squared probabilities.
Scatter tuple statistics by channel address and use F = M - H for
unit multiplicities. For repeated rows aggregate multiplicities first
and use the general F formula. Restore any removed log scales in log Z.
Tile contexts and use log-domain evaluation if products or squares lose
range. Reuse accepted partitions where practical; rejected trials need
no moment products.

For K sites, U tuples, R_ctx channels and V tokens, each trial still
costs O(U R_ctx V + K U V). The Fisher adds matrix products on accepted
steps. For n logits, forming the weighted Gram matrix costs O(n m²)
with O(n m) history for m >= 1. Savings require enough avoided sweeps
to pay for these costs. Unique contexts and large joint factorial states
can make even the partition check expensive.

### What converges

In exact arithmetic every accepted gain dominates the continuous GIS
gain. Since Q <= 0, objective values converge and GIS gains tend to zero.
Every finite accumulation point therefore matches moments and globally
maximizes this concave fixed-design Q. Compact level sets in the chosen
gauge ensure accumulation; uniqueness there also gives iterate convergence.
Separation can send logits to infinity, and redundant factors can drift.
There is no general acceleration rate or guarantee of a finite solution.

One accepted step suffices for generalized EM with an exact full-data
posterior and nondecreasing remaining auxiliary terms. This implies
nondecreasing observed likelihood across outer iterations, without a
global optimality claim for the latent model. Shared transition parameters,
changing gates or penalties require checking the entire affected objective
and establishing a valid fallback for it. Subsampled checks and stale
posteriors do not establish the full-data guarantee.
