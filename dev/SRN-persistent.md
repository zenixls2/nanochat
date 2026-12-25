# Persistent prefix memory queried by the source site

This is a derivation, with no experimental results. In the
[lag mixture](SRN-transition.md), all origins receive the same fresh
destination distribution. Here each source site chooses how to read the
entire observed prefix. The memory persists even if the latent state changes.

## One causal edge

Let `z_t=(k,i)` be the controller and site that emit `x_t`. Score `x_t`
before writing it. On edge `t -> t+1`, draw

    r | i           ~ W[i,:]
    s | r,x_1:t     ~ U[x_s,r] / Z_t[r]       for 1 <= s <= t
    j | s,x_1:t     ~ V[x_s,:]
    l | j,k         ~ S[j,k,:].

The next state is `(l,j)`. This replaces the site transition T and keeps
the controller transition S. For a site-only model take one controller.
W, U, V and S are row simplexes over their last index. Use strictly
positive keys U so every queried coordinate has support from the first
write. The initial state uses the usual prior; no empty-prefix read is
needed. A length-L likelihood has L emissions and L-1 edges.

The position attention and marginal transition are

    Z_t[r]       = sum_{s<=t} U[x_s,r]
    a_t[i,s]     = sum_r W[i,r] U[x_s,r] / Z_t[r]
    P_t[i,j]     = sum_{s<=t} a_t[i,s] V[x_s,j]
    A_t[ki,lj]   = P_t[i,j] S[j,k,l].

Summing over s gives `sum_r W[i,r]=1`; summing over j,l then gives a
stochastic edge. Each coordinate performs a causal softmax over positions
with logits `log U[x_s,r]`. The query mixes these **separately normalized**
reads. Normalizing the dot product `W[i,:] U[x_s,:]^T` over s would change
the coordinate weights to be proportional to `W[i,r] Z_t[r]`.

## Exact forward memory

Start Z and B at zero. With `u=U[x_t,:]`, `v=V[x_t,:]`, update

    Z_t = Z_{t-1} + u
    B_t = B_{t-1} + u^T v
    H_t[r,j] = B_t[r,j] / Z_t[r]
    P_t = W H_t.

Expanding the outer products gives the position sum above exactly.
For R coordinates and J sites the memory has `R(J+1)` scalars and costs
`O(RJ)` per write. A filtered row for controller k reads it as
`(f_t[k,:] W) H_t` before applying S. No position matrix or dense P is
needed. These are sufficient statistics for future reads at fixed weights.
Equivalently a prefix histogram `n_t[x]` gives `Z_t=n_t U` and
`B_t=U^T diag(n_t) V`, useful when changing weights.

## Smoothing and expected counts

Freeze parameters for the E-step. Let `f_t` be the normalized filter after
emission t. Let `g[l,j]` be next-emission likelihood times the next
backward message divided by the next predictive likelihood, with terminal
backward message one. Suppress t on local quantities:

    q[k,r] = sum_i f_t[k,i] W[i,r]
    d[k,j] = sum_l S[j,k,l] g[l,j]
    b[k,r] = sum_j H_t[r,j] d[k,j]
    beta_t[k,i] = sum_r W[i,r] b[k,r].

Thus `f_t * beta_t` gives smoothed state probabilities for the usual
prior and emission updates. The complete edge posterior is

    f_t[k,i] W[i,r] U[x_s,r] V[x_s,j] S[j,k,l] g[l,j] / Z_t[r].

It sums to one by the scaling of g. Marginalizing gives per-edge counts

    delta_W[i,r]   = W[i,r] sum_k f_t[k,i] b[k,r]
    delta_S[j,k,l] = S[j,k,l] g[l,j] sum_r q[k,r] H_t[r,j]
    D_t[r,j]       = sum_k q[k,r] d[k,j]
    m_t[r]         = sum_j D_t[r,j] H_t[r,j].

Here `m_t[r]` is posterior coordinate mass. A particular occurrence s
receives joint credit `U[x_s,r] V[x_s,j] D_t[r,j]/Z_t[r]` for `(r,j)`.
Sum over all future reads of that occurrence with a reverse scan:

    F_L = 0
    F_t[r,j] = F_{t+1}[r,j] + D_t[r,j] / Z_t[r]
    C_t[r,j] = U[x_t,r] V[x_t,j] F_t[r,j]
    N_U[x_t,r] += sum_j C_t[r,j]
    N_V[x_t,j] += sum_r C_t[r,j].

Update F **before** crediting the write at t. Each edge contributes one
unit to each of the four count tables after aggregation. Normalize rows
of accumulated W, S and V counts for maximum likelihood, retaining old
rows if unused. U needs an additional term.

## The key denominator and two EM choices

For candidate keys `U'`, the relevant expected complete log likelihood
for the position model is, up to constants,

    Q(U') = sum_{x,r} N_U[x,r] log U'[x,r]
            - sum_{t,r} m_t[r] log (sum_x n_t[x] U'[x,r]).

Sum edges within each sequence and then across sequences. Counts and m
stay frozen. With a one-token prefix the position is certain and the two
terms cancel on that edge. Normalizing accepted counts alone would learn
from this forced choice.

One generalized EM update optimizes row logits of U' with a line search
that increases Q. The derivative before the simplex chain rule is

    G[x,r] = N_U[x,r]/U'[x,r] - sum_t n_t[x] m_t[r]/Z'_t[r].

Compute the second term by accumulating `m_t/Z'_t` backwards and adding
the running vector to row `x_t` at each write. Recompute candidate
denominators for each trial. The difference of log terms gives no general
concavity guarantee in U'.

Alternatively, augment the latent data to obtain a closed-form EM step.
After choosing r, repeatedly propose a uniform prefix position and draw
`c ~ U[x_s,:]`. Accept when `c=r`. Success probability is `Z_t[r]/t`;
summing the geometric series gives precisely the required position law.
The accepted draws give N_U. Conditional on r, the expected number of
rejections at a particular position s with label `c != r` is
`U[x_s,c]/Z_t[r]` (one-trial event probability divided by success
probability). The rejected history is independent of the accepted draw
given r and the prefix. Hence add, using old keys,

    E_L = 0
    E_t[r] = E_{t+1}[r] + m_t[r]/Z_t[r]
    N_reject[x_t,c] += U[x_t,c] (sum_r E_t[r] - E_t[c]).

Row-normalize `N_U + N_reject`. The uniform proposal factors are
parameter independent. This is exact EM for the augmented model, with
the same observed likelihood; it requires no sampling. Small success
probabilities can make rejected counts dominate and convergence slow.
Maintain positive support, for example by specifying a positive count
prior for a MAP objective. The two updates are alternatives.

## Retention and replay

* **What persists.** An old occurrence keeps its unnormalized contribution.
  Its share in coordinate r falls as `1/Z_t[r]` times its key. Repeated
  tokens accumulate mass; identical occurrences are indistinguishable.
  Permuting the prefix leaves the memory unchanged, though the filter can
  still encode order. With uniform keys all sites read the empirical mean
  of V. A persistent read gives no guarantee of retaining a particular
  latent state as in the [hold model](SRN-retention.md).
* **Block boundaries.** Carry the filter, Z and B across contiguous
  blocks, including the edge across each boundary. Reset at independent
  sequence boundaries. For exact smoothing, checkpoint forward states
  and memory, replay each block forward at the frozen weights to recover
  local filters, scales and reads, then scan backwards carrying beta, F
  and, for augmented EM, E across blocks. Reset reverse accumulators at
  sequence ends. This avoids storing every prefix matrix and avoids
  subtracting long floating-point sums to recover short prefixes.
* **After learning.** Old Z and B generally become stale when U or V
  changes. A retained histogram rebuilds the current memory; recovering
  the filter under new weights requires ordered replay from the sequence
  start or a checkpoint computed under those weights. A final histogram
  alone cannot recover all intermediate denominators for the position
  objective. Updating weights between blocks while carrying stale state
  changes the training procedure and loses the exact batch EM guarantee.
