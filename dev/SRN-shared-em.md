# R67: EM with a shared latent controller

Use a joint belief on `(u,v,c)` of shape `4 x 4 x 16`: two four-way
coordinates and a 16-way controller. Write `m,n,C` for these sizes.
The next state is `(i,j,d)`, with `d = c'`. One transition is

    P[(u,v,c),(i,j,d)] = K[c,d] A[d,u,i] B[d,v,j].

Each factor is stochastic in its last index, so every source row has
unit mass. Draw d once for both coordinates. Keep the full joint belief;
separately averaging A and B would draw two controllers and change P.
Assume one transition between observations, a free initial distribution
pi, and separate emission parameters. No extra depth distribution is
implicit here.

## Scaled forward and backward passes

Store each controller slice as an `m x n` matrix. Let `E_t[d]` contain
the probability of the observed token at each destination given the
observed prefix, normalized over the vocabulary at that state. Use `*`
for elementwise multiplication, juxtaposition for matrix products, and
`<X,Y>` for the sum of elementwise products.

Start with `F_1 = pi`. For each time t:

    z_t      = sum_d <F_t[d], E_t[d]>
    X_t[d]   = F_t[d] * E_t[d] / z_t
    M[d]     = sum_c K[c,d] X_t[c]
    L[d]     = A[d]^T M[d]
    F_{t+1}[d] = L[d] B[d]

Skip the transition at the last token. `F_t` is the predictive belief,
`X_t` the filter, and `sum_t log z_t` the sequence log likelihood.
Require positive predictive mass. Store X and z; recompute M and L in
the reverse sweep to save space.

Initialize `beta_T` to ones. For the edge from t to t+1, use

    H[d]      = E_{t+1}[d] * beta_{t+1}[d] / z_{t+1}
    R[d]      = H[d] B[d]^T
    G[d]      = A[d] R[d]
    beta_t[c] = sum_d K[c,d] G[d]
    gamma_t[c] = X_t[c] * beta_t[c].

The same gamma formula applies at T. Scaling by the forward normalizer
makes gamma sum to one over all slices together.

## Sufficient statistics without a dense edge posterior

The smoothed mass of one edge is

    X_t[c,u,v] K[c,d] A[d,u,i] B[d,v,j] H[d,i,j].

Sum out all indices except those of the factor being counted. For K,
the sum over i,j is G. For A and B the sum over c gives M, allowing
reuse of R and L respectively:

    N_K[c,d] += K[c,d] <X_t[c], G[d]>
    N_A[d]   += A[d] * (M[d] R[d]^T)
    N_B[d]   += B[d] * (L[d]^T H[d]).

Each table gains total mass one per edge. At fixed d all three gains
sum separately to the posterior mass of controller d at t+1. These
identities follow by summing the same edge mass in different orders.

Accumulate under frozen old parameters across sequences, resetting the
filter at each boundary. The transition objective is the sum over
factors of `sum N log parameter`; normalize each count row over its
last index, retaining old rows at zero exposure. Average `gamma_1` for
pi. Fit emissions using gamma, pooling tied states. For normalized
product emissions use the [R60 objective](SRN-factor-em.md); raw token
counts alone omit its state-dependent log normalizer.

## Cost of conditioning on both c and c'

With `A[c,d]` and `B[c,d]`, each source controller can choose different
coordinate dynamics even for the same destination controller. In the
forward pass sum `K[c,d] A[c,d]^T X_t[c] B[c,d]` over c. In reverse,
form L, R and G per pair using `X_t[c]` in place of M and the pair's
matrices. Sum `K[c,d] G[c,d]` over d for beta. Use the same K count
with pair-specific G; multiply each pair's A and B count formulas by
`K[c,d]` since X now replaces the weighted M.

| Transition | Stored entries | Free row parameters | Forward multiply-adds per edge |
|---|---:|---:|---:|
| Destination only | 768 | 624 | 6,144 |
| Both controllers | 8,448 | 6,384 | 36,864 |
| Dense 256-state | 65,536 | 65,280 | 65,536 |

For destination only the forward cost is `C²mn + Cmn(m+n)`: mix
controllers first, then transport each slice once. Both-controller
conditioning costs `C²mn(1+m+n)` for direct contractions including
weighted accumulation. Reverse and count passes have the same respective
orders. Pair conditioning still imposes a product within each block.
The shared version ties those blocks across c and saves work precisely
because the sum over c moves inside both matrix products.

These are arithmetic counts, excluding emissions. Small matrix dispatch,
memory traffic, sequential filtering and vocabulary normalization can
dominate runtime. The shared sweep needs `O(TCmn)` stored filter values
plus `O(Cmn)` working space and parameter/count tables. Neither sweep
requires a time series of dense edge posteriors.

## What can bind

For a fixed source state the output pair law is a mixture of products.
Its covariance for probes f and g is the covariance over `d ~ K[c,:]`
of `(A[d] f)[u]` and `(B[d] g)[v]`. For example, split d into two
equal-probability groups in every K row. Apply identity to both
coordinates in one group and XOR both low bits with one in the other.
Each low bit becomes fair while their parity survives indefinitely.
This realizes the [R66 control](SRN-binding.md) with fixed state count.

There is still no feedback from u,v into K. At fixed c, the next i
marginal cannot depend on v, nor j on u. More strongly, a signed pair
contrast with zero row and column sums in every controller slice keeps
that property: mixing preserves the zeros and stochastic transport
preserves them on both sides. Both-controller conditioning also has
this limitation. Evidence can break the invariant; unobserved transport
alone cannot convert such a contrast into a marginal signal. A readout
using only those marginals misses it. Preserving parity in one parameter
setting establishes capacity, with no guarantee of learned retention,
readout quality or speed.
