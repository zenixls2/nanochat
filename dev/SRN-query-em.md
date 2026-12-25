# R46–48: exact credit for repeated causal queries

This derivation uses one token for both key and value. The
[R54 implementation](SRN-requery.md) delays the key by one position.
Use the delayed indices for K, its scatter and exposure, and retain
the current indices for V. The recurrence is unchanged.

Theory for the [R15 conditional model](SRN-emission.md). As in the
[auxiliary loop](SRN-loop.md), only the emission uses the temporary walk.
The ordinary time transition still leaves the incoming controller and site.

## R46: choose a depth, then query at each step

At target t, the shifted inputs `x_1,...,x_t` include BOS and end just
before `y_t`. For each head r and site j define

    Z_tr  = sum_{s<=t} K[x_s,r]
    H_trj = sum_{s<=t} K[x_s,r] V[x_s,j] / Z_tr
    P_t   = Q H_t.

K is positive. Q (site to head) and V (token to site) have simplex rows.
Each step draws a head from the current site, a prefix occurrence s with
probability `K[x_s,r]/Z_tr`, then a site from `V[x_s,:]`. Repeated tokens
contribute once per occurrence. All steps share the same prefix. H and P
have unit row sums, so every depth gives a normalized distribution.

Let W choose depth d in 0 through 3 given incoming site i. A global depth
mixture ties all W rows. With R15 gate product `D_t(v)`, define

    E_tj(v) = B[j,v] D_t(v) / sum_u B[j,u] D_t(u)
    b_0 = E_t(: , y_t)                       (column over sites)
    h_l = H_t b_{l-1},  b_l = Q h_l          (l = 1,2,3)
    F_ti = sum_d W[i,d] b_d[i].

Use F in scaled time forward/backward. The MLX convention may omit the
common `D_t(y_t)` from every b and F for posterior calculations; restore
it for likelihood. Normalize each endpoint emission before mixing.

## R47: posterior counts without dense site transitions

Freeze parameters. Suppress t below. Let gamma be the smoothed incoming
site posterior summed over controllers and `f = gamma / F` elementwise.
Conditional on the incoming site, the future is independent of the walk.
Thus the depth posterior jointly with i is `f[i] W[i,d] b_d[i]`. Sum it
over t for W (also over i for tied rows).

Index the walk by **remaining** steps. Set `a_3 = f .* W[:,3]`. Descend
through l = 3,2,1:

    u_l     = Q^T a_l
    a_{l-1} = f .* W[:,l-1] + H_t^T u_l.

The first term injects paths starting at that depth. The second propagates
all longer paths one step. Multiplying `a_l` by `b_l` elementwise restores
the suffix likelihood, giving joint site mass for paths reaching level l.
Consequently the endpoint posterior and step counts are

    eta_t       = a_0 .* b_0
    C_Q[i,r]    = Q[i,r] sum_{t,l>=1} a_l[i] h_l[r]
    L_trj       = sum_{l=1}^3 u_l[r] b_{l-1}[j]
    C_H[t,r,j]  = H_trj L_trj
    n_tr        = sum_j C_H[t,r,j].

Use eta for both observed and model expectations in R15 emission GIS;
retain the original time posteriors for time parameters. Depth zero gives
endpoint credit only. Per target eta sums to one and summed head usage
equals posterior mean depth, as does total query credit.

Expanding H, the joint expected count for `(t,r,s,j)` with `s<=t` is
`L_trj K[x_s,r] V[x_s,j] / Z_tr`. Exchange the source and target sums:

    R_srj    = sum_{t>=s} L_trj / Z_tr
    C_V[v,j] = V[v,j] sum_{s:x_s=v} sum_r K[v,r] R_srj
    C_K[v,r] = K[v,r] sum_{s:x_s=v} sum_j V[v,j] R_srj.

Accumulate across sequences after resetting scans at sequence boundaries.
Mask padding and preserve scan carries across chunks of the same sequence.
These are inclusive reverse sums. C_K and C_V count the same draws, so
their totals agree with C_Q. Normalize W, Q and V counts by row, retaining
unused rows. K needs the denominator correction below.

For T positions, R heads and J sites, the extra walk and source credit cost
is `O(3 T R J)` excluding table initialization and the R15 calculation.
MLX can reduce query counts by matrix products over positions and scatter
source counts by token. H and L need at most `O(T R J)` storage; reverse
chunks can recompute H from saved prefix carries and carry R across chunks.
Neither site pairs nor source-target pairs need a dense array.

## R48: generalized M-step for normalized keys

Hold C_K and n fixed. Write `m_tv` for the number of occurrences of v
through t. The key part of the expected complete log likelihood is

    A(K) = sum_{v,r} C_K[v,r] log K[v,r]
           - sum_{t,r} n_tr log(sum_v m_tv K[v,r]).

Each head permits arbitrary common rescaling. In log keys A is concave
(linear minus weighted log-sum-exp). At the old K the log-key gradient is
`C_K - K .* U`, where

    U[v,r] = sum_{s:x_s=v} sum_{t>=s} n_tr / Z_tr.

This costs one further reverse scan and token reduction. For each head
the gradient sums to zero because total draws equal total exposure
weighted by K. Normalizing raw positive counts alone misses exposure.

The tangent lower bound `-log z >= -log z0 - (z-z0)/z0` makes A at least
a constant plus `sum (C_K log K' - U K')`, tight at the old keys. Its
separable maximum is `K'[v,r] = C_K[v,r]/U[v,r]` for positive counts and
exposure. Keep unexposed entries. With strictly positive factors, positive
exposure implies positive credit; if a zero count occurs at positive
exposure, shrink that entry by a positive factor below one. Interpolation
from old to proposed keys in linear space also increases or preserves the
bound by concavity. Finally divide each head by its column sum if desired:
this preserves A and H exactly. Further inner steps refresh Z and U only.

If K instead must sum to one **across heads per token**, column rescaling
is unavailable. Maximize the same minorizer on each row: for positive
counts choose `K'[v,r] = C_K[v,r]/(U[v,r]+lambda_v)` with lambda above
`-min_r U[v,r]` chosen so the row sums to one. The sum decreases strictly
from infinity to zero. With a feasible positive floor, clamp each term
from below at the floor and solve the same sum constraint (zero counts
take the floor unless slack goes to a minimum-exposure zero-count head).
Equivalently, a feasible line search accepting only increases of A works
on boundary cases. Simply row-normalizing the unconstrained update has
no such guarantee.

The ascent claim concerns a frozen full-batch E-step with nondecreasing
updates of every auxiliary block. Online count averaging, smoothing and
finite-precision MLX execution require separate justification.
