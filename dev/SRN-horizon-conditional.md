# Multi-horizon conditional scores for R61 and R62-B

Theory only. Use [R61](SRN-precision.md) within a token and the
[R62-B joint filter](SRN-future.md) across tokens. For fixed nonnegative
weights maximize the composite log score

    L = sum_{t,k} w_tk log p_theta(x_{t+k} | x_{1:t}),   k >= 1.

Take each prefix from its BOS reset and keep targets within that segment.
Each term observes only its own endpoint after the prefix. Even when the
corpus supplies intervening tokens, marginalize them. Overlapping terms
need no independence assumption for differentiation. Use natural logs;
negate and divide by log 2 for loss in bits.

## Evidence and the prefix derivative

Index a pre-emission state by i=(h,z), previous token and joint site.
With E_i(v)=G[h,v] U[z,v]/Z[h,z], define the masked operator

    K_m[(h,z),(v,z')] = m(v) E_i(v) T[z,z'],    T = C P.

Write K for the all-ones mask, K_y for a singleton, and 1 for a column
of ones. Start with b concentrated on BOS with site law pi. For one term:

    a = b K_{x_1} ... K_{x_t}       B = a 1       W = a/B
    r = K^(k-1) K_y 1               A = a r       p = A/B = W r
    y = x_{t+k}.

K is stochastic, so the transition after y integrates out. Assume positive
evidence probabilities and differentiate all shared parameters:

    d log p = d log A - d log B
            = (da/B) (r/p - 1) + W dr/p.

The scalar prefix likelihood cancels exactly: writing da = W dB + B dW,
the dB contribution vanishes because W(r/p - 1)=0. The remaining prefix
term is dW r/p. Freezing W loses it unless the filter derivative has zero
contraction with r. For example, if r is constant across reachable states
with fixed support, the prefix term vanishes. At t=0 a learned pi can still
contribute.

## Exact signed smoothing statistics

Let S_pre be the complete-path gradient of log initial mass plus log
emissions and transitions through step t. Let S_fut include the k-1
skipped emissions and transitions and the endpoint emission. Write + for
the path posterior given prefix and endpoint, and 0 for the posterior
given prefix alone. Differentiating each path product and dividing by
its evidence sum gives

    grad log p = E_+[S_pre] - E_0[S_pre] + E_+[S_fut].

Equivalently the prefix difference is E_0[(r(i)/p - 1) S_pre], with i
the state after the prefix. The endpoint reweights earlier hidden paths
even though their observed tokens agree. Extending the denominator by
unobserved future steps adds zero expected score by normalization.

For explicit marginals, let f_j be the normalized forward row after j
masks (prefix singletons, skips, endpoint). Propagate backward columns
by g_{j-1}=K_{m_j} g_j from terminal ones. For the numerator g_t=r;
for the denominator stop at t with g_t=1. In either pass the edge mass is

    xi_j(i,l) = f_{j-1}(i) K_{m_j}[i,l] g_j(l)
                / (f_{j-1} K_{m_j} g_j).

Initial mass is proportional to b(i) g_0(i). Common backward rescaling
cancels. Subtract denominator marginals on the prefix, keep numerator
marginals in the future, then sum with w_tk. By linearity, terms sharing
t can use one prefix backward sweep seeded with
`sum_k w_tk (r_tk/p_tk - 1)`. This seed is signed: propagate through
prefix operators divided by their **forward** observation scales, using
those same scales as edge denominators. Its contraction with W is zero,
so normalizing it as a posterior would divide by zero.

## From marginals to parameter scores

* For emission counts H_i(v), sum signed edges over destination sites.
  With row activation multiplicities x_ia (including gates addressed by
  the actual latent h on skips), the raw logit score for row a, token v is
  `sum_i x_ia [H_i(v) - E_i(v) sum_u H_i(u)]`. This includes the derivative
  of Z. Even a known prefix token can have a changed site assignment.
* For initial site counts I, the softmax score is `I - pi sum_z I_z`;
  marginalize I first for a factorized prior. Each posterior has unit mass,
  so the signed total is zero.
* Sum signed edges over token indices for site counts D, omitting the
  terminal transition. Their differential is `sum_ij D_ij dT_ij/T_ij`
  on positive support. With fixed rho and the infinite geometric law,
  `dT=C (dP) C/rho`. Thus with R=D/T elementwise, signed elementary
  counts are `P .* (C^T R C^T)/rho`. For each Kronecker factor A_f sum
  these counts by its source and destination coordinates to obtain N_f.
  Its row-logit score is `N_f[a,b] - A_f[a,b] sum_c N_f[a,c]`.

For R61's finite tail assignment use the actual polynomial
`C_n = rho sum_{s=0}^{n-1} q^s P^s + q^n P^n`, q=1-rho. Differentiate
`T=C_n P` by the product rule with
`d(P^s)=sum_{j=0}^{s-1} P^j (dP) P^{s-1-j}`, including any explicit row
normalization by the quotient rule. The infinite count formula is only
approximate for that cutoff. These identities concern real arithmetic.

## What GEM can guarantee

For old parameters theta and candidate phi, let Q+ be the numerator
posterior expectation under theta of the complete log joint at phi.
Jensen gives, per term,

    Delta log p >= Delta Q+ - Delta log B.

The prefix evidence penalty must move with phi. Subtracting the prefix
EM lower bound reverses the needed inequality: the exact change equals
`Delta Q+ - Delta Q0 + KL_+ - KL_0`, where each KL compares old to new
path posteriors for its evidence. The KL difference has no fixed sign.
Signed counts give the correct tangent, but can be negative; ordinary
count normalization and the [positive-count GIS bound](SRN-precision-gem.md)
do not certify conditional ascent.

A sufficient generalized EM step increases the weighted sum of Q+ minus
the exact log prefix evidences with numerator posteriors fixed. Alternatively
check the actual composite objective after refiltering every affected
prefix and recomputing horizons. Neither guarantee extends automatically
from a minibatch to the corpus. Holding W fixed permits ordinary future-only
EM for that surrogate; refreshing W changes the objective being optimized.

One useful exception: with unit weights on every consecutive k=1 term
from BOS, log evidences telescope to the segment log likelihood. Ordinary
exact likelihood GEM then applies. More generally, collect coefficients
of identical observed evidences before choosing an update; a remaining
negative prefix coefficient prevents the usual nonnegative weighted EM
argument. A skipped endpoint generally supplies a different evidence
event from a fully observed longer prefix.
