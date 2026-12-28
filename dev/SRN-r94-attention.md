# R94: Metal attention weights and reverse pass

Static design review only. No tests, integrity run, or timings.

## Where to fuse

Start inside `nanochat/srn_lastkv_fast.py:reads`, between the score products
and `w @ v`. Keep the matrix products in MLX. A custom VJP for the weights
can eliminate the broadcast gathers, masks, normalization intermediates and
their reverse graphs while retaining GEMMs for the value and feature axes.
It still materializes weights and their incoming gradients.

`scripts/srn_r93.py` builds `radius_qk` and `write`. In
`nanochat/srn_fusion.py:forward`, this forces fixed evidence, 16-token
chunks and four exits. `nanochat/srn_exits.py:layers` reads:

* `i=0`: dynamic KV, `position` only.
* `i=1`: dynamic KV, `position2` and `short`. Append **here** to evidence
  before reading. On later chunks the dynamic history can differ from evidence.
* `i=2,3,4`: the same accumulated evidence KV, both tables, fresh queries.
  Fixed evidence still receives gradients from every use. If caching sigmoid
  keys, compute them once per anchor in the differentiable graph.

For batch B, chunk length T and prefix including this chunk N, both score
tensors are `[B,T,N]`. The signed lag is `N-T+t-j` for row t and key j.
Return `[B,H*T,N]`, H=1 or 2, with **all long rows first** within each
batch. The downstream split is along axis 1. Keep projection, `short-att`,
the memory update and the exit loss outside the primitive. Let autodiff
combine their contributions. Specialize implicit lag only for this verified
suffix layout; retain the existing path for arbitrary lag matrices.

## Row equations

Suppress batch and query indices. Share `D_j = q·k_j / sqrt(8)` and
`R_j = sigmoid(q)·sigmoid(k_j)` across tables. For each table b of length L:

```text
local  = {j : 0 <= lag_j < L}
remote = {j : lag_j >= L} if N > L else empty
m = max_local(D_j + b[lag_j])
e_j = exp(D_j + b[lag_j] - m) on local, zero elsewhere
p_j = e_j / sum(e)
r_j = R_j on remote, zero elsewhere
S = sum(r) + 1e-6
u_j = r_j / S
W_j = p_j + u_j
```

The two supports are disjoint **within** a table. A key may be local for
one table and remote for the other. Row mass is `1 + sum(r)/S`.
Renormalizing W would change the model.

For output `Y = W @ V` and cotangent A, MLX supplies `G = A @ Vᵀ` and
`dV = Wᵀ @ A` over the concatenated rows. For each table use its own G:

```text
c = sum_local(G_j * W_j)
f = sum_remote(G_j * W_j)
a_j = W_j * (G_j - c)    on local,  zero elsewhere
h_j = (G_j - f) / S      on remote, zero elsewhere
dD_j = sum_tables a_j
dR_j = sum_tables h_j
db[l] = sum_{batch,t,j : lag_j=l} a_j   for this table only
```

Indeed `du_j = dr_j/S - u_j * sum(dr)/S`. The second term produces f;
there is no extra factor of `u_j` in h. Even a zero remote score can have
a nonzero derivative. For constant G=g the local derivative vanishes and
the remote derivative is `g*1e-6/S²` in exact arithmetic. Keep epsilon
inside S in both passes. Saving `1/S` avoids reconstructing it from a
nearly unit remote mass. With FP32 weights, W and these row reciprocals
suffice for the VJP.

For reference, writing `Q'=sigmoid(Q)`, `K'=sigmoid(K)`:

```text
dQ = (dD @ K)/sqrt(8)  + (dR @ K')  * Q' * (1-Q')
dK = (dDᵀ @ Q)/sqrt(8) + (dRᵀ @ Q') * K' * (1-K')
```

Leave these products to autodiff when D and R are inputs. Scale exactly
once. Lag and lengths have no cotangents.

## Metal schedule

1. Try one SIMD group per `(batch,t)` for the short R93 prefixes. Assign
   `j = lane + n*simd_width`; specialize the small tile count and H.
   Use signed indices and predicate loads before indexing b. For each
   table reduce local max and remote sum, then reduce the shifted exponential
   sum. Keep per-lane scores in registers and write W once. Lane zero writes
   the reciprocal per table and row. Skip R entirely if no table has `N>L`.
2. Backward uses two SIMD sums per table for c and f. Load W and G once
   per tile if register pressure allows. Accumulate dD and dR in registers
   across tables, then write each score gradient once. Inactive lanes
   contribute neutral elements and participate in every collective.
3. Before combining a across tables, store each local contribution at
   `[batch*T+t,l]` in a separate partial buffer per table, width `min(L,N)`.
   For suffix lag each l maps to exactly one `j=N-T+t-l`. Explicitly zero
   missing entries (`j<0`), e.g. with a separate lane-strided lag loop.
   Reduce rows in FP32 with a fixed tree and zero-pad to L. This avoids
   atomic contention on common lags. For H=1 the reduction can instead
   gather the valid diagonals directly from dD. For H=2 the combined dD
   loses the individual table contributions. MLX must still sum gradients
   across calls sharing a parameter.
4. Start with contiguous FP32 score, weight and cotangent buffers; handle
   strided upstream views explicitly or fall back. Use a separate single-table
   signature when short is absent. For longer prefixes bound register use
   with rereads or a threadgroup reduction across SIMD groups. Keep a
   reference fallback until dispatch and scratch costs are measured.

## Edge cases for future verification

* Check first and last rows, partial chunks, `N=L-1,L,L+1`, L=1, unequal
  and equal table lengths, and prefixes crossing SIMD boundaries. The
  diagonal is local, lag L is remote, and future weights and score gradients
  are exactly zero. Clipped indices in the reference give no masked bias
  gradient. Positive table lengths and a valid diagonal guarantee a finite
  local maximum for finite scores. Reject unsupported empty layouts or
  defer to the reference; an all-masked softmax has no defined distribution.
* Cover empty remote rows even when `N>L`, saturated sigmoid features,
  tiny remote sums, extreme finite logits and independent cotangents for
  each half. Compare both table gradients separately, including unused
  tails, then Q, KV and shared parameter gradients over multiple chunks.
  Local bias gradients sum to approximately zero per table. Compare with
  tolerances because reduction order can change rounding.
* Before any execution, review and extend integrity coverage to the new
  path and follow the repository guard requirements. This proposal makes
  no speed or numerical parity claim.
