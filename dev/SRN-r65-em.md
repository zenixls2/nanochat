# R65: EM for causal lookup of observed successors

## Prediction

Before predicting `y_t`, the memory contains one entry per completed
adjacent pair in the current sequence:

    J_t = {j : 1 <= j <= t-2}
    key_j = y_j,    value_j = y_{j+1}.

Reset at sequence boundaries. Score first, then append `(y_{t-1}, y_t)`
if `t >= 2`. For example, after `a b a`, a query from `a` can retrieve
`b` from the first entry or `a` from the second. The last `a` has no
observed successor yet.

For nonempty memory let `p = y_{t-1}`. Draw a channel `c` from the
stochastic row `Q[p,:]`, draw a position from that channel, and copy
its value exactly. With `K[a,c] = exp(theta[a,c]) > 0`,

    Z_tc     = sum_{j in J_t} K[y_j,c]
    w_tcj    = K[y_j,c] / Z_tc
    k_t(p,j) = sum_c Q[p,c] w_tcj
    L_t(v)   = sum_{j in J_t} k_t(p,j) [y_{j+1} = v].

The key normalizer runs over positions within each channel. Repeated
keys contribute once per occurrence. Each column of w over positions
sums to one, so the soft kernel k and the copy distribution L both
have unit mass. All positions participate; there is no pruning.

Copy alone assigns zero probability to unseen values. For a full
sequence likelihood, take a normalized positive base emission `B_t`
and a copy probability `g_p` strictly between zero and one:

    P_t(v) = (1-g_p) B_t(v) + g_p L_t(v).

Use `P_t = B_t` alone when memory is empty, with no gate draw.
This gate is one choice of interface to the base model. The derivation
below assumes separate parameters and a base conditional on the observed
prefix. The log likelihood is `sum_t log P_t(y_t)`.

## E-step and categorical updates

Using old parameters, for each nonempty memory compute

    r_tcj = g_p Q[p,c] w_tcj [y_{j+1} = y_t] / P_t(y_t)
    R_tc  = sum_j r_tcj
    b_t   = (1-g_p) B_t(y_t) / P_t(y_t).

Thus `b_t + sum_c R_tc = 1`. Matching the target enters only in the
posterior through the deterministic emission. Every position still
contributes to Z. Later memory depends only on observed tokens, so
future likelihood factors cancel from these local posteriors.

Pool counts across sequences. For times with nonempty memory and
previous token p, let `D[p,c] = sum_t R_tc` and `H[p] = sum_t b_t`.
The categorical ML updates are

    Q_new[p,c] = D[p,c] / sum_d D[p,d]
    g_new[p]   = sum_c D[p,c] / (H[p] + sum_c D[p,c]).

Retain unexposed rows. These formulas allow boundary optima; for a
strictly interior gate, constrain it to `[epsilon, 1-epsilon]` and
clip the update to that interval. Fit the base with weights `b_t`
(one for empty memory), e.g. by weighted counts for a categorical row.

## Key objective, denominator gradient and GIS

Hold the E-step fixed. Define prefix multiplicities and posterior counts

    n_t(a) = sum_{j in J_t} [y_j = a]
    C_ac   = sum_{t,j} r_tcj [y_j = a].

Here and below t ranges over nonempty memories. The key part of the
expected complete log likelihood is

    F(theta) = sum_ac C_ac theta_ac - sum_tc R_tc log Z_tc
    Z_tc     = sum_a n_t(a) exp(theta_ac).

At a candidate theta define `s_tc(a) = n_t(a) K[a,c] / Z_tc`. Then

    d log Z_tc / d theta_ac = s_tc(a)
    M_ac = sum_t R_tc s_tc(a)
    d F / d theta_ac = C_ac - M_ac
    d F / d K[a,c]   = (C_ac - M_ac) / K[a,c].

The denominator charges every available key in proportion to its
current mass. Both C and M sum over a to `sum_t R_tc`. Multiplying a
whole K column by a positive constant changes no prediction. The Hessian
per channel is `-sum_t R_tc (diag(s_tc) - s_tc s_tc^T)`, negative
semidefinite. Finite stationary points therefore maximize F.

For generalized iterative scaling (GIS), each position activates exactly
one key indicator. For simultaneous log increments `delta_ac`, apply
`log x <= x - 1` to the ratio of new to current normalizers:

    Z'_tc / Z_tc = sum_a s_tc(a) exp(delta_ac)
    F(theta + delta) - F(theta)
      >= sum_ac {C_ac delta_ac - M_ac (exp(delta_ac) - 1)}.

The bound is tight at zero. Maximizing each term for positive counts gives

    delta_ac = log(C_ac / M_ac)
    K_new[a,c] = K[a,c] C_ac / M_ac.

If `M_ac = 0`, positivity implies `C_ac = 0`; leave that entry alone.
For `C_ac = 0 < M_ac`, use a finite negative step to preserve positivity.
Equivalently clip all log steps to a finite interval containing zero,
treating the zero-count optimum as minus infinity. This still maximizes
the bound within that interval. Columns may be rescaled after each step.

Recompute Z and M at every inner iteration while keeping C and R fixed.
One such ascent step gives generalized EM when the remaining blocks also
increase or preserve their objectives. Maximizing F fully gives the key
M-step when a finite maximizer exists. A single normalization of posterior
key counts omits the prefix-dependent denominator and has no such guarantee.
