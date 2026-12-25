# R65: Exact forecasts from a persistent observed prefix

Treat the observed prefix `h` as external evidence. At a forecast boundary
retain a distribution `b_h` over controller–site pairs and a single
read-only memory `M_h`. Every latent path can query that memory, even
after changing both controller and site. **Suspend writes for the entire
unknown continuation.** This specifies a conditional forecast law; the
choice of boundary matters.

## What the prefix stores

For each observed position `p`, compute a strictly positive key `u_p`
of width R and a probability vector `v_p` over J destination sites.
Both are deterministic functions of observed data through p, with fixed
weights. Using the [persistent prefix read](SRN-persistent.md), store

    Z[r]   = sum_{p in h} u_p[r]
    C[r,j] = sum_{p in h} u_p[r] v_p[j]
    H[r,j] = C[r,j] / Z[r]
    P[i,j] = sum_r W[i,r] H[r,j].

Each row of W is a probability vector. For an empty prefix use a specified
prior distribution for each row of H. Otherwise `sum_j C[r,j] = Z[r]`,
so P is stochastic. Expanding C shows that a query first chooses r,
then a position proportional to its key in coordinate r, then a site
from that position's value. The sketch therefore implements this read
exactly in `R(J+1)` scalars. It need not preserve the prefix itself:
token-only keys and values discard order. Position or causal context
features can distinguish occurrences; computing them may require extra
encoder state. Add increments to C and Z before normalizing.

## Propagating all future mass

Take `s=(k,i)` to be the state about to emit. One possible frozen edge is

    B_M(x)[ki,lj] = E[ki,x] P_M[i,j] S[j,k,l]
    A_M           = sum_x B_M(x).

E and S are stochastic over their last indices. More generally any
nonnegative joint token–transition kernels with `A_M 1 = 1` work,
including token-dependent transitions. With `M=M_h` throughout,

    Pr(x_1:n | h, frozen) = b_h B_M(x_1) ... B_M(x_n) 1
    b_after_d             = b_h A_M^d
    Pr(X_{d+1}=x | h, frozen) = b_after_d B_M(x) 1.

Summing a wildcard position replaces its factor by A because all
branches use the same subsequent kernels. Induction gives every finite
continuation probability and arbitrary gaps; summing the last token
recovers the shorter law. Thus one can propagate through d unknown
steps with d matrix–vector products. Listing every string still takes
exponential output space. Even a specified token inside this forecast
selects a B factor without writing to memory.

## Three ways to reach or move the boundary

* **Replay.** Start with the original prior and empty sketch. Reprocess
  observed tokens in order using the original update schedule. This
  reconstructs both the filter and the sketch. Applying the final sketch
  to earlier predictions would expose later evidence.
* **Conditional reset.** Encode h into `M_h` and initialize the forecast
  from a specified prior or learned `rho(h)`. A reset can retain the
  entire sketch while discarding latent history. It gives the replay
  law if its initial distribution equals the replay filter, or if the
  two distributions agree on every frozen continuation.
* **Observed online teacher forcing.** For the emission-first example,
  score a newly observed x by `p = sum_s b[s] E[s,x]`. For `p>0`,
  condition to `a[s]=b[s] E[s,x]/p`, append x to obtain `M'`, then
  set `b'[lj]=sum_ki a[ki] P_M'[i,j] S[j,k,l]`. This matches the
  write-before-transition timing of the persistent prefix read. Replay
  with that schedule gives the same pair by induction. A new forecast
  freezes the updated pair's memory.

In particular, conditioning a frozen forecast on its first token uses
`b B_M(x)/p`, with the old M. Online assimilation can already differ on
the next prediction. Multiplying successive online scores evaluates the
adaptive model. Its unknown suffix generally requires branching over
updated sketches; the frozen matrix power does not marginalize it.

## Where merging fails

Even deterministic token writes diverge across unknown token branches.
Hidden-dependent writes can diverge **within one observed prefix**.
For example, start one coordinate with unit mass on site 1. Two equally
likely hidden histories add mass 1 or 3 on site 2. The mean probability
of reading site 2 is `(1/2 + 3/4)/2 = 5/8`; reading the mean sketch
gives `2/3`. Freezing now preserves that uncertainty. A mean read can
also lose correlations with the querying state or with later reads.

Exact propagation then needs a joint law over state and possible
memories, or a proven sufficient reduction such as the
[finite register](SRN-r64-closure.md). A deterministic write computed
from a shared observed-prefix filter is another model: it is common
across paths during observation, but may still vary across hypothetical
future observations. The frozen proof requires shared evidence at the
boundary and no subsequent branch-dependent changes to that evidence.
