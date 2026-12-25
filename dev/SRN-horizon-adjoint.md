# R62-B: one adjoint for separate future endpoints

Use the finite law in [SRN-future.md](SRN-future.md). Hold the normalized
prefix belief `W0[h,z]` fixed, including when differentiating. Let `H` be
the furthest requested offset, with offset 1 the next token. Combine weights
of requests for the same offset and token into `a[t,v] >= 0`. Maximize

    L = sum_{t,v: a[t,v]>0} a[t,v] log p_t(v)
    p_t(v) = Pr(X_t = v | prefix).

Each term has its own missing history. For instance, scoring `x` at 1 and
`y` at 3 uses `p_1(x)` and `p_3(y)` with both intervening draws (1 and 2)
integrated out for the latter. Neither endpoint supplies evidence to the
other. Conditioning on `x` would change the objective.

## Forward: share every skip

With `V` tokens and `n` joint sites, cache `Z = G @ U.T` and `T = C @ P`
as in R62-B. At each `t = 1,...,H` compute

    A = W_{t-1} / Z
    D = G.T @ A
    J = U.T * D
    p_t = J @ ones(n)
    W_t = J @ T                         # omit at H

Here `*` and `/` act elementwise. Include the BOS gate row when needed
at the first step. Save only requested probabilities for the objective
and reverse seeds `q_t[v] = a[t,v] / p_t(v)` (zero for unrequested
entries). A positive-weight zero probability gives `L = -infinity` and
no finite log derivative; do not silently clip it.

## Reverse: add endpoint seeds

Initialize `B_H = 0` and all count accumulators to zero. For `t = H,...,1`
recover `A,D,J` from the forward pass and compute

    R = q_t[:,None] + B_t @ T.T
    E = U.T * R
    B_{t-1} = (G @ E) / Z

`B_t` is the derivative of the sum of terms strictly after `t` with
respect to `W_t`. The direct derivative through the row sums of `J` is
`q_t` broadcast over sites; the derivative through `W_t` supplies the
second summand in `R`. Thus the reverse message is a **sum** of weighted
single-endpoint likelihoods, each divided by its own marginal probability.
Never multiply the two summands or use a joint evidence mask. Preserve
absolute scale if rescaling messages. Discard `B_0` for the fixed prefix.

## Sufficient statistics for shared parameters

At each reverse step accumulate the following weighted posterior counts:

    N_G += G * (A @ E.T)                 # previous token, emitted token
    N_U += (J * R).T                     # site, emitted token
    N_Z += W_{t-1} * B_{t-1}             # previous token, site
    N_T += T * (J.T @ B_t)               # site, next site

For a single endpoint `(k,y)` these are the expected counts given only
`X_k=y` and the prefix, multiplied by `a[k,y]`. Emissions run through
`k`; transitions run only through `k-1`. Indeed, the local emission mass
for `(h,z,v)` is `A[h,z] G[h,v] U[z,v] R[v,z]`. Summing out one index
gives each of the first three updates without forming a three-way tensor.
The transition uses only later seeds because the current token is read
before moving. Consequently the per-step mass of each emission update
is `sum_{k>=t,v} a[k,v]`, and transition mass is `sum_{k>t,v} a[k,v]`.

For positive entries the derivatives with respect to **log factors** are

    S = N_Z / Z
    dL/dlog G = N_G - G * (S @ U)
    dL/dlog U = N_U - U * (S.T @ G)
    dL/dlog T = N_T

The subtractions differentiate `Z`; raw positive counts alone miss this
dependence. For ordinary derivatives, including at structural zeros,
accumulate `A @ E.T`, `(D * R).T`, `J.T @ B_t` in place of the respective
positive counts and subtract `S @ U`, `S.T @ G`, zero respectively.
Assume positive normalizers. Apply the chain rule through tied factors
and stochastic parameterizations. For example, given ordinary gradient
`F = dL/dT`, propagate `F @ P.T` to `C` and `C.T @ F` to `P`, including
any dependence of `C` on `P` under the fixed restart cutoff. These are
local derivatives of the real-valued law with the cutoff held fixed.

## Cost and checkpointing

Both sweeps together cost `O(H (V² n + V n²))` after setup. No separate
reverse sweep per endpoint is required. Persistent kernels and statistics
cost `O(V² + V n + n²)` plus sparse request storage. Forward scoring alone
needs `O(V n)` working space. Saving each input belief for reverse costs
`O(H V n)`; recompute the local intermediates as needed.

Alternatively save `W_0,W_b,W_{2b},...`. Visit blocks in reverse, replay
each from its left checkpoint with identical kernels and unconditional
skips, retain only that block's input beliefs, and carry the right boundary
adjoint into the block. Release the block after its reverse sweep. This
adds at most one forward sweep and uses `O((H/b + b) V n)` belief storage,
minimized near `b = sqrt(H)`. Seeds can also be recomputed during replay.
