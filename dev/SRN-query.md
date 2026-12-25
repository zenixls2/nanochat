# R27–29 proposal: context controls when a state moves

[R26](SRN-transition.md) mixes a recurrent step with a fresh destination
independent of the origin. Its [single-seed pilot](SRN.md#r1826-dynamic-transitions-on-apple-silicon)
showed no benefit from distant reads. Can a read instead preserve a useful
state selectively? The following is a derivation, with no experimental results.

## R27: a causal hold probability

Write `a=(k,i)`, `b=(l,j)`, `A[a,b]=T[k,i,j] S[j,k,l]`. After emitting
`x_t` at `a`, for each edge `t -> t+1`:

1. Draw `h ~ w` over offsets `{0,1,8,32}`. Read `y_th=x_{t-h}` (BOS
   before sequence start), then draw `r ~ U[y_th,:]`.
2. Draw `d ~ Bernoulli(G[r,a])`. If `d=1`, keep both controller and
   site. Otherwise draw `j` from T and then `l` from S as above.

Thus `w` and each U row are simplexes; each G entry is independently
in `[0,1]`. Lag zero reads the current observation. There is no extra
recurrent weight. With `I[a,b]=1[a=b]`,

    Q[t,r] = sum_h w[h] U[y_th,r]
    g[t,a] = (Q G)[t,a]
    A_t[a,b] = (1-g[t,a]) A[a,b] + g[t,a] I[a,b].

Rows sum to one. The complete joint is the initial state probability
times all conditional emission probabilities times one factor per edge:

    w[h] U[y_th,r] × { G[r,a] I[a,b]          if d=1
                      (1-G[r,a]) T[k,i,j] S[j,k,l] otherwise }.

The read is causal because it governs the **next** state. Score `x_t`
before incorporating it. Carry history across scan blocks within a sequence.

## R28: exact batch EM

Use a normalized filtered row `f_t`, emission likelihood vector `E_t`
given the observed prefix, and predictive probability `c_t`. Start at
`p_1=pi`; set `c_t=sum_a p_t[a] E_t[a]`, `f_t=p_t .* E_t / c_t`.
With terminal `beta_L=1`, write vectors by component regardless of orientation:

    p_{t+1} = (f_t .* (1-g_t)) A + f_t .* g_t
    v_t = E_{t+1} .* beta_{t+1} / c_{t+1}
    m_t = A v_t
    beta_t = (1-g_t) .* m_t + g_t .* v_t
    gamma_t = f_t .* beta_t.

The edge posterior for `(a,b,h,r,d)` is the complete edge factor above
times `f_t[a] v_t[b]`: the scale in v already normalizes it. In particular
`sum_a gamma_t[a]=1`. Define two arrays **before** weighting by the coin:

    H[t,a] = f_t[a] v_t[a]
    M[t,a] = f_t[a] m_t[a].

Summing out b gives joint posterior mass for `(a,h,r)` equal to
`w[h] U[y_th,r]` times `G[r,a] H[t,a]` for holds or
`(1-G[r,a]) M[t,a]` for recurrent draws. A recurrent draw may return
to a itself. Counting every diagonal edge as a hold biases both updates.

Accumulate over all valid edges under one frozen parameter snapshot.
The expected log joint weights `log w`, `log U`, `log G`, `log(1-G)`,
`log T`, `log S` by the corresponding counts below. Maximize by normalizing
w globally and U, T, S along their last axes; set
`G=C_hold / (C_hold+C_draw)` elementwise. Keep old parameters for
zero-total rows or coins. Update learned pi from sequence-start gamma;
use gamma at **all** positions for the emission objective. A length-one
sequence contributes no edges. Exclude padding and cross-sequence edges.

## R29: sufficient statistics by matrix products

Stack edges as rows, with `N` edges, `D=K*J` states (J sites), R coordinates
and four lags. `.*` denotes elementwise multiplication; `^T` is transpose.
Let F and V stack f and v (V here is a backward message array).

    C_hold = G .* (Q^T H)
    C_draw = (1-G) .* (Q^T M)
    B = H G^T + M (1-G)^T
    for each h:
        L = w[h] * U[y[:,h],:] .* B
        C_w[h] += sum(L)
        scatter_add_rows(C_U, y[:,h], L)

B integrates the two outcomes over origins for each candidate coordinate.
Both outcomes train w and U. Repeated tokens and BOS accumulate with
multiplicity. No division by g or its complement is needed. As a check
on the derivation, totals for w, U and the two coin counts combined
each equal N.

For a dense recurrent kernel, `P=F .* (1-g)` gives
`C_A=A .* (P^T V)`. Reshape to `[k,i,l,j]`, sum over l for T and
over i then reorder for S. Alternatively exploit the two stages directly:

    X[t,k,j] = sum_i P[t,k,i] T[k,i,j]
    Y[t,k,j] = sum_l S[j,k,l] V[t,l,j]
    C_T[k,i,j] = T[k,i,j] sum_t P[t,k,i] Y[t,k,j]
    C_S[j,k,l] = S[j,k,l] sum_t X[t,k,j] V[t,l,j].

X is the forward intermediate before applying S; Y is the backward
intermediate before applying T. Each transition table totals `sum(C_draw)`.
Use batched matrix products over k or j. Transition work is
`O(N (D(J+K) + DR + 4R))`, with `O(N(D+R))` message and read storage
plus parameters and counts. Stream one lag at a time, or chunk reductions
with boundary messages preserved. Neither an edge-by-state-pair tensor
nor an edge-by-coordinate-by-state tensor is necessary.

### Integration and limitations

- Give checkpoints an explicit transition type. R26's `route` detection,
  scaled A and additive `jump` in `scripts/srn_core.py` would score the
  wrong model. Keep A unscaled and apply the forward equation after
  filtering in training, replay and scoring. Frozen inference can cache
  `U G` by token if vocabulary-by-D storage is affordable.
- Exact likelihood ascent requires valid positive sequence likelihoods,
  full batch posteriors and maximization of the full auxiliary objective
  (an increase suffices for generalized EM). Positive pseudocounts change
  the objective to MAP with prior parameters `1+count_added`. Online
  averaging, clipping, shrinkage and approximate emission updates need
  separate justification. Initialize inside the support and break rank
  symmetry; identical coordinates can stay identical.
- The gate changes dwell time only: conditional on leaving a, destination
  probabilities remain proportional to the off-diagonal A row. A sticky
  base row can obscure the coin; an absorbing row makes its gate
  unidentifiable. Near-unit holds can slow mixing. R26's contraction
  bound does not transfer. Low rank applies to `U G`, not generally to
  `diag(g_t)(I-A)`.
- Changing only lag h at fixed f changes the next prior in TV by at most
  `sum_a f[a] |delta g[a]| (1-A[a,a]) <= w[h]`. This follows from the
  distance between a point mass and its A row. Prefix replay also
  changes f and possibly emissions. To isolate distant token content,
  replace only those reads with BOS while retaining w, and distinguish
  that intervention from forcing `g=0` or retraining a constant gate.
  BOS itself can signal boundaries. None of these comparisons alone
  establishes long-range reasoning.
