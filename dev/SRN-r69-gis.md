# R69 design note: discounted GIS for R68G

## What is conditioned on

Follow `Geometric.predict` and `Geometric.learn` in `nanochat/srn_geometric.py`,
`Nested` in `srn_nested.py` and `Conditional.features` in `srn_conditional.py`.
Index a position by \(i=(b,\text{sequence},t)\), with batch \(b\), input
\(x_i\) (initially BOS 1015), and target \(y_i\). Set

    h = x // 32,  l = x % 32
    r_before_first = 0,  r_t = (r_{t-1} + x_t % 2)/2
    c = (h,l,r),  f(s,c) = [onehot16(s), onehot32(h), onehot32(l), 1-r, r].

The trace includes the current input and resets per sequence. The last two
features are fractional. The 82 features are nonnegative and sum to four.
For vocabulary size 1024 stack log `b` and log `gate` as rows of \(\theta\):

    u_v(s,c) = B_sv + H_hv + L_lv + (1-r) T_0v + r T_1v
    A(s,c) = log sum_v exp u_v(s,c),   p_v(s,c) = exp(u_v - A).

Thus the trace interpolates **log** factors. The gate factor for a given
observed token cancels in comparing sites, but the site-specific partition
functions remain. The emission is at the final read site \(s\). Sum over
controllers and latent paths to get its smoothed responsibility \(\gamma_{is}\).
In the notation of `SRN-geometric.md` this is `(f D)*e` with `f=W/(D e)`
(there `f` denotes entrance weights). Intermediate visits receive no emission.

## Frozen discounted complete-data criterion

At batch \(n\) use \(a_i=w_i\prod_{j=b+1}^n\lambda_j\), with insertion weight
\(w_i\) including any mask or batch normalization and \(0\le\lambda_j\le1\).
Freeze each posterior at insertion. In the expected complete log likelihood,
transition, proposal and acceptance terms are constant for this block. Each
final-site indicator contributes its expectation times \(u_{y_i}-A\). Hence

    N_jv = sum_is a_i gamma_is f_j(s,c_i) 1[y_i=v]
    M_s(dc) = sum_i a_i gamma_is delta_{c_i}(dc)
    Q(theta) = <N,theta> - sum_s integral A(s,c) M_s(dc)
    E_jv(theta) = sum_s integral f_j(s,c) p_v(s,c) M_s(dc)
    grad Q = N - E(theta).

Both N and M obey `old * lambda_n + incoming`. The negative Hessian integrates
`(f fᵀ) ⊗ (diag(p) - p pᵀ)` and is positive semidefinite. The gradient needs
the **current** softmax on old contexts. Discounting old E evaluated at old
parameters generally fails this identity. Refreshing historical posteriors
would define another problem requiring inference over historical sequences.

## Gauge and one GIS step

Adding a constant across vocabulary to any feature row preserves p and Q.
Also add a vocabulary vector to every row of one block and subtract it from
every row of another: each block has unit mass. On a full Cartesian design
with two distinct trace values these exhaust the gauge: subtract a reference
token's logits, vary one block at a time, and each block's change must be
constant across its levels, with the four changes summing to zero. Observed
support can have further null directions. One identification sets reference
token coefficients to zero and absorbs baseline H, L and T rows into B.
Row centering alone leaves the block ambiguity; clipping depends on the gauge.

For an increment d, bound the log partition change by
`log E_p exp(f·d_v) <= E_p exp(f·d_v) - 1`. Jensen with weights `f_j/4`
then gives the touching lower bound

    Q(theta+d)-Q(theta) >= sum_jv [N_jv d_jv - E_jv (exp(4 d_jv)-1)/4].

Each positive-count coordinate maximizes its term at `log(N/E)/4`.
Adding epsilon to both counts subtracts a nonnegative quantity
`epsilon * ((exp(4d)-1)/4 - d)` from the bound, retaining contact at zero.
Moving any fraction in [0,1] toward that smoothed proposal preserves
nonnegative gain, including when counts vanish. R68G centers each log row
at its midrange, adds `eta * log((N+.5)/(E+.5))/4`, clips to ±7, then
normalizes B probabilities by row sum and gate factors by row max. If the
starting centered row lies in the box, clipping only shortens coordinates.
The final normalization is gauge. This argument requires matched N and E
and covers one frozen emission objective only. R68G uses current-batch
statistics; its damping schedule is not historical discounting. Neither
joint online ascent nor exact geometric inference follows from this bound.

## Exact storage and a counterexample

For arbitrary parameter revisits it suffices to keep N and a sparse table
of M keyed by **joint** `(h,l,r)` with a 16-vector per key. For K keys this
costs `82*1024 + 16*K` scalar entries plus keys; stream the vocabulary
contractions over keys. Equal designs can be merged. More generally a fixed
set of additive moments suffices if its span contains all partition functions
on the support (up to parameter-independent terms), or all needed expectation
integrands for gradient queries. A fixed parameter snapshot needs just its
own E. With token-only gates K ≤ 1024. A genuinely discrete trace with R
levels gives K ≤ 1024 R. Exact real arithmetic at length 64 also has finite
support: at time t starting from 1 the trace is a dyadic with denominator
2^t and leading bit fixed by token parity. BOS further restricts the support.
Floating-point collisions reduce it. Thus fixed-length R68G admits a finite
table in principle; exponential support can still dwarf the observed stream.

To see why first moments fail, fix the current token to zero and all targets
to one common token. After BOS, take two variable parity bits then zero.
The four traces are `1/16 + k/8`, k=0,1,2,3. Compare equal mass on k=0,3
with equal mass on k=1,2, holding site proportions fixed. These position
measures have identical N and feature totals. Give one token logit r and
all others zero at every site. Its probability `exp(r)/(1023+exp(r))` is
strictly convex here, so its expected high-token feature count is larger
for the outer pair. Even storing E at uniform logits would not distinguish
the two. This is a counterexample for weighted emission records, with no
assumption about the other positions' posterior updates.

More strongly, take K distinct attainable traces at a fixed token, arbitrary
positive masses m_k, and use logit `a+r` for that one output. Summing its
site expectations gives, with `z=1023 exp(-a)` and `q_k=exp(r_k)`,

    F(z) = sum_k m_k q_k / (z + q_k).

Equality on any open interval implies equality of rational functions;
the distinct poles have residues `m_k q_k`, recovering every mass. Thus
fewer than K independent linear statistics of the masses cannot answer
all such queries (perturb a positive vector along a null direction).
Any continuous real-valued summary also needs K dimensions by invariance
of domain, or K−1 for fixed total. For integer masses in 1…U, exact
distinguishability needs at least `K log2 U` bits with variable total.
These bounds include any stored N and concern exact arbitrary queries,
not approximate answers, pathological infinite-precision encodings, or
a claim of unbounded support at fixed length. Without a length or precision
cap, increasing the prefix length supplies arbitrarily many distinct traces.

## Choices for R69

* **Exact frozen history:** retain the joint table or replay weighted
  contexts with frozen final-site masses. Recompute E after each step.
  A finite window is exact for its own truncated objective.
* **Bounded table:** quantize r consistently in training and prediction
  to define a different finite model. Binning only historical M approximates
  Q; for fixed logits and bin error δ the partition error per unit mass is
  at most `δ max_v |T_1v-T_0v|` by log-sum-exp Lipschitz continuity.
* **Bounded stochastic work:** sample discounted records and recompute
  current expectations with appropriate sampling weights. Unbiased sums
  do not make their log ratio unbiased or guarantee ascent. Alternatively
  keep R68G's batch update, or explicitly label a moving E as a heuristic.
