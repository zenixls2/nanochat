# R30 and R33: reversible transport and exact replay

These are proposed extensions of the [SRN filter](SRN.md) and its
[context-dependent transition](SRN-transition.md). The examples below
are analytic checks, with no experimental results.

## R30: what survives a mixture?

Use row distributions over the finite joint controller/site state. Fix
the observed context and parameters for both inputs. Let

    K = sum_r w_r P_r,    w_r >= 0,    sum_r w_r = 1,

where `P_r` sends state `i` to `σ_r(i)` and may include identity. The
weights are shared across origins. For `d=p-q`, write `d=u-v` for its
positive and negative parts. Each has mass `TV(p,q)=||d||_1/2`. Since K
preserves mass, subtracting the overlap gives the exact loss:

    TV(pK,qK) = TV(p,q) - sum_j min((uK)_j, (vK)_j).

Thus a **particular pair** keeps its distance iff no destination receives
both signs of d through positive-weight routes. Equivalently, at each j
the nonzero `d[σ_r^{-1}(j)]` all have the same sign. For
`K=(1-a)I+aP`, `0<a<1`, this says `d[j] d[σ^{-1}(j)] >= 0` everywhere.
Zeros matter: opposite signs can be separated by zeros on one cycle.

**Every pair** keeps its distance iff K is a permutation. Apply the
overlap test to all distinct point masses: n nonempty row supports must
be disjoint in n columns, hence each is a singleton. Conversely a
permutation just reorders the absolute differences. By nonnegativity
all active permutations must then coincide. For identity plus P this
requires an endpoint weight or `P=I`. A context may select a different
permutation at each step if the compared inputs share that selection.
For different contexts an additional term `TV(qK_x,qK_y)` enters the
triangle bound; even equal inputs can diverge.

Three distinctions:

* With a two-state swap, point masses end at distance `|1-2a|`. At
  `a=1/4` the matrix is invertible but its inverse has rows `(1.5,-.5)`
  and `(-.5,1.5)`. After m steps inversion amplifies contrast errors by
  `2^m`. At `a=1/2` both inputs give the same uniform output. Both kernels
  satisfy detailed balance under the uniform law.
* With a four-cycle and `a=1/2`, starts 1 and 3 have disjoint one-step
  supports `{1,2}` and `{3,4}`. After two steps their laws are
  `(1,2,1,0)/4` and `(1,0,1,2)/4`, distance `1/2`. A maximum row distance
  (Dobrushin coefficient) of one only certifies a surviving pair.
* Keeping the route as an output gives joint masses `w_r(pP_r)_j`;
  summing absolute differences separately per route preserves TV.
  Marginalizing r can lose it. Sampling and saving one route recovers
  that trajectory but does not compute the marginal likelihood.

For repeated identity-plus-P updates the binomial expansion gives
`K^m = sum_k BinomialPMF(k;m,a) P^k`. On a cycle of length L the modes
have multipliers `1-a+a exp(2πik/L)`; for interior a every nonconstant
mode has modulus below one. Only cycle totals survive indefinitely.
Pure permutations preserve distances but cannot make states with
identical future emission laws distinguishable to the readout.

## R33: compose evidence in chronological order

Use the SRN convention: state t emits, then moves. For a fixed observed
prefix let `D_t=diag(b_t)` contain the observed token probabilities,
and let `K_t` use at most the prefix through t. Set `K_n=I` at the final
observation when no further prediction is needed. For an inclusive block:

    M_t = D_t K_t
    M[l:r] = M_l ... M_r
    s = p_l M[l:r] 1
    p_{r+1} = p_l M[l:r] / s

Here `1` is a column of ones. The block mass s is the conditional
likelihood: each intermediate normalization divides the remaining
linear product by that same scalar, so `s=product_t c_t` where
`c_t=p_t b_t`. If s is zero there is no posterior. Retain log scales
for likelihoods; a block may be rescaled by a **single** positive scalar
with its log recorded. Independent row normalization loses evidence.

For a deterministic block store destination map σ and likelihood vector
e: row i has one possible entry `e[i]` at `σ(i)`. Composing `(σ,e)`
then `(τ,f)` gives `(τ∘σ, e .* f[σ])` by following each start. This
costs linear work per merge. For mixtures, distribute over all route
pairs with their weights, adding contributions at coincident entries,
or multiply full matrices. Route sequences can grow exponentially;
the matrix can become dense. Repeated squaring applies to identical
whole operators. Identical transitions alone do not suffice.

**Order check.** Start `(1/2,1/2)`, use `D=diag(.9,.1)` twice with a
swap between observations. `D P D=.09 P`, giving mass `.09` and a
uniform posterior. Moving the swap to the end gives `D² P`, mass `.41`
and posterior `(1,81)/82`. Even a pure permutation gives no general
posterior TV guarantee: conditioning `(1,0)` and `(.99,.01)` on
`b=(.01,.99)` raises distance from `.01` to `.5`.

## Backtracking and checks for an implementation

* **Undo a filter step.** For a known permutation, gather
  `a_t[i]=p_{t+1}[σ_t(i)]`, divide componentwise by positive `b_t`,
  then normalize to recover `p_t`. Zero likelihoods erase information;
  tiny ones magnify roundoff. For general mixtures or lost context, save
  the incoming prior, history needed by the gates and emissions, model
  version and accumulated log likelihood at checkpoints. Restore and
  replay the unchanged prefix, then recompute the edited suffix. A block
  tree can reuse only nodes whose actual factors remain unchanged.
* **Infer past states given later evidence.** With `a_t=p_t D_t/c_t`,
  start `h_n=1` and form `g=D_{t+1} h_{t+1}/c_{t+1}`, `h_t=K_t g`.
  The smoothed mass is `a_t[i] h_t[i]`; route r from i to `σ_r(i)`
  has posterior mass `a_t[i] w_{t,r} g[σ_r(i)]`. This follows by
  multiplying prefix, route and suffix factors. A whole block passes
  a suffix column h to `M[l:r] h / s` at its entrance. To sample a path
  draw the last state from `a_n`, then for known next state j draw
  `(i,r)` proportional to `a_t[i] w_{t,r} 1{σ_r(i)=j}`; the denominator
  is `p_{t+1}[j]`. Future factors cancel given j and fixed observations.
* **Proposed checks.** Enumerate tiny state and route paths including
  duplicate routes. Compare summed likelihood, filtered and smoothed
  laws and route counts with sequential and split-block calculations.
  Check route masses sum to one per transition and their origin and
  destination marginals match adjacent smoothed laws. Include the swap,
  four-cycle, noncommuting evidence and impossible observations above.
  Compare checkpoint rollback after a token edit with fresh replay,
  including log scales and lagged context. Check that changing a future
  token leaves earlier predictions unchanged.

These identities assume fixed factors for each observed history. A gate
depending on the evolving posterior generally requires recomputation for
each incoming prior. Exact algebra alone establishes neither a numerical
round trip nor a speedup, improved language modeling or long-range use.
