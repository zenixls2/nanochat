# R85 — constrained credit for latent depth

Research proposal. For each valid shifted token, condition on a causal
prefix `x` and a declared incoming cache. Let `D ∈ {1,2,3,4}` select an
exit on the shared [R84 trajectory](SRN-r84.md). Let `p_d(y|x)` be its
normalized vocabulary distribution, including any endpoint mixture.
Marginalize endpoints **before** assigning depth credit. This derivation
assumes the depth choice does not change the future cache.

## Two separate floors

Set `a = 0.05`, `C = {v : Σ v_d = 1, v_d ≥ a}`. A causal gate with
logits `g(x)` can implement the prior as

    s = softmax(g),    π_d = a + (1 − 4a) s_d = .05 + .80 s_d.

Each depth thus has at least 5% predictive mass and at most 85%
(bounds approached for finite softmax logits). Predict with
`P(y|x) = Σ π_d p_d(y|x)`. Only training uses the observed `y` to form

    b_d = log π_d + log p_d(y|x)
    L = logsumexp(b),    r_d = exp(b_d − L).

The Bayes posterior `r` can be arbitrarily close to zero despite the
prior floor. Impose the second floor on the variational posterior `q`
per token, independently of batch averages. For positive emissions,

    F(q,θ) = Σ q_d (b_d − log q_d)
           = L − KL(q || r)
           = Σ q_d log p_d(y|x) − KL(q || π).

The constrained E-step maximizes `F` over `C`, hence minimizes
`KL(q || r)` in that direction. Its unique optimum follows from strict
concavity. The training loss `−F*` equals mixture NLL plus the projection
gap. Report causal mixture NLL separately.

## Finite water-filling

With multiplier `λ` for the sum and `μ_d ≥ 0` for `q_d ≥ a`, stationarity
of the KL minimization gives

    log(q_d/r_d) + 1 + λ − μ_d = 0,    μ_d(q_d − a) = 0.

Thus free entries share `q_d/r_d = c = exp(−1−λ)` and pinned entries
require `c r_d ≤ a`. Equivalently `q_d = max(a, c r_d)` with unit sum.
The sum increases strictly once any entry is free, so the required
scale is unique.

Sort `b` ascending, retaining depth indices. For `k = 0,1,2,3` in order,
provisionally pin the first `k` entries to `.05`. On the remaining suffix
use

    log q_i = log(1 − .05 k) + b_i − logsumexp(b_{k+1:4}).

Accept as soon as the smallest suffix entry reaches the floor; restore
the original order. Otherwise pin that entry and repeat. Assigning it
more than its provisional share decreases the remaining proportional
scale, so previously pinned entries still satisfy their inequalities.
The last candidate has one free entry of `.85`. This takes at most four
candidate evaluations, with no root tolerance. Equality can go either
way. Recenter on the suffix maximum before exponentiating; a true zero
likelihood makes the positive-floor bound `−∞` and needs investigation.

For `r = (.01,.05,.24,.70)`, pinning `.01` scales `.05` below the floor.
The result is `(.05,.05,.90×24/94,.90×70/94)`. Clipping once and
renormalizing violates the floor; affine smoothing like the prior would
also move feasible posteriors that should stay unchanged.

## Gradient and relation to EM

For fixed constraints and smooth finite scores, uniqueness gives the
envelope gradient, including at changes of active set:

    ∇θ (−F*) = −Σ stopgrad(q*_d) [∇θ log π_d + ∇θ log p_d(y|x)].

Recompute responsibilities at current weights. Detached weighted joint
cross-entropy suffices for this gradient; add `Σ q*_d log q*_d` to its
value to report the actual loss. Keep gradients through the shared loop,
endpoint mixture and prior. For the affine prior above the gate derivative
is `.80 s_j (Σ q*_d s_d/π_d − q*_j/π_j)`, generally different from
`π_j − q*_j`. Saturated logits can still receive tiny gradients.

Ordinary EM uses `r`, making the bound tight at the current parameters,
then maximizes the expected complete log likelihood at fixed responsibilities.
Here an active floor leaves a gap. Exact coordinate ascent can guarantee
nondecreasing constrained bound, with no corresponding guarantee for
the marginal likelihood. A minibatch gradient update lacks even that
bound guarantee. When `r ∈ C`, the value and gradient locally agree
with mixture maximum likelihood to first order.

## Failure modes and proposed checks

* **Rank collapse:** identical exit distributions give `r = q* = π`,
  zero gate signal and a rank-one matrix of exit probabilities. Floors
  guarantee mass only. Shared states can converge, and gradients can
  cancel. On matched histories track singular values of depth-centered
  normalized states and predictive distributions (maximum rank three),
  pairwise JS divergence and changes in NLL under uniform routing.
  Compare with a fixed-depth baseline; gate entropy alone cannot show
  specialization.
* **Cost and bias:** scoring all four exits saves no loop computation.
  The floor forces credit even for very poor exits. Track pin counts,
  projection gap and causal NLL by depth and token stratum. A policy
  that commits depth-dependent KV needs evaluation on its own histories;
  tokenwise projection does not marginalize those histories.
* **Projection checks:** cover feasible, tied, cascading and extreme
  finite scores, all four pin counts, permutations and common score
  shifts. Verify unit mass, both floors, free ratios, pinned inequalities
  and objective agreement with independent enumeration of active sets.
* **Gradient checks:** compare finite differences of the reoptimized
  bound against detached gradients for emissions, shared weights and
  gate logits. Include a floor boundary and the identical-exit case.
  Check `L − F* = KL(q* || r)` and zero gap for feasible `r`.
* **Causality:** change only the held-out target at a fixed prefix.
  Prior, exit distributions and predictive mixture must stay identical;
  responsibilities may change. Verify normalization over the vocabulary
  and keep posterior-weighted predictions out of evaluation.
