# R77 proposal: filter the prefix before the compact read

**Implementation choice.** The text below is an alternative design. The
screened Y/YZ implementation instead uses positive potentials
`sigmoid(rms(E[x]) @ site.T) + 1e-5` on the already shifted input,
including BOS. It uses the **filtered** marginal after consuming that input
and chains it through P1 then P2. The potentials define a conditional
state model, not normalized token likelihoods. Gradients enter both the
shared transition and the embedding/site weights. No auxiliary loss is
added. Only the final filter scores tokens. Its own posterior is never
fed to the same position. `predict` computes the auxiliary recursion in
plain MLX for an independent check of the fused forward and backward.

In `nanochat/srn_repr.py`, R76 `compact` reads the destination of a
uniform starting site. Replace that starting distribution with the
predictive site marginal of a second 80-state filter. Give this filter
its own forward state and evidence, sharing `w["pi"]`, `A`, `b`, the
token gate and the transport kernels initially. This choice adds no
parameters. It estimates a posterior under a simpler observation model;
it is **not** the posterior of the final vector-conditioned model.

## What is known when predicting token t+1?

At row `t`, `x[t]` is known and `y[t]` is the next token. Before calling
`compact`, use the raw `gate` from `encode`, before adding `vec @ E.T`.
For site j and vocabulary item v define

```
B[j,:] = softmax(b[j,:])
G[t,v] = exp(gate[t,v] - max_v gate[t,v])
L[t,j,v] = B[j,v] G[t,v] / (G[t,:] @ B[j,:])
```

Let `K[t]` be the same capped depth-d transport as in `objective`
(identity at zero). Only rows `0:T-1` need observations. Compute
`u[t] = K[t] @ L[t,:,x[t+1]]` for those rows. In MLX, slice **each**
kernel on time, call the compact arm's `emission(p, gate[:-1], None,
arm, x[1:])`, then `transport(sliced_path, observed, d, "cap")`.
This gathers one outcome per row without materializing `[T,B,16,V]`.
The common numerator `G[t,x[t+1]]` cancels in filtering; the site-specific
denominator must stay. For extreme logits compute log likelihoods with
log-sum-exp and subtract the maximum over sites before exponentiating.

With batch indices suppressed and state `a = 16*c + j`:

```
r[0]   = pi
p[t,a] = r[t,a] * u[t,a % 16]
f[t]   = p[t] / sum_a p[t,a]
r[t+1] = f[t] @ A
q[t,j] = sum_c r[t,16*c+j]
```

Return `r[0:T]`, including the initial row. For `T=1` broadcast `pi`
and skip evidence entirely. By induction `r[t]` depends only on tokens
through `x[t]`: the last update used the model at row `t-1` and observed
`x[t]`. Returning `f[t]` at row `t` would expose the answer. Reset at
each independent sequence boundary; never shift across batch columns,
padding boundaries or splits. No target argument belongs in this helper.

## Read and score

Pass `q[T,B,16]` into `compact`. For each existing round with kernel `P`
replace `P.mean(-2) @ p["site"]` by

```
dest = (q[..., None, :] @ P)[..., 0, :]
site_read = dest @ p["site"]
```

Use the same starting `q` in both rounds to isolate the change; chaining
destinations would also change the second round under uniform weights.
Depth zero still has no site read. Uniform `q` recovers R76 algebraically.
An optional interpolation `(1-alpha)/16 + alpha*q` gives a matched control
at zero; a zero coefficient also blocks gradients through this branch.

Keep `objective`, the final `sequence_nll`, and `predict`'s full-vocabulary
filter separate and unchanged. Both call the same modified `encode`.
The final filter starts from `pi`, scores each target once and advances
on its own vector-conditioned likelihood. Do not multiply auxiliary
scales into the loss or seed the final filter with `r[t]`. Each final
conditional remains normalized because the new read is fixed before
choosing the outcome. There is no cycle through the vector logits.

## Parallel MLX implementation and gradients

Batch the gate, evidence, transport and vector work over time and batch.
For a differentiable time-parallel reference, each observation induces
the row-vector operator `M[t] = diag(tile(u[t],5)) @ A`, implemented by
row scaling. Compose adjacent intervals left to right. An inclusive
parallel prefix over `T-1` operators gives all required advances:

```
U = mx.tile(u, (1, 1, 5))                     # [T-1,B,80]
S = U[..., :, None] * A                      # FP32
k = 1
while k < T-1:
    C = S[:-k] @ S[k:]                       # earlier on the left
    C = C / C.sum(axis=(-2,-1), keepdims=True)
    S = mx.concatenate([S[:k], C], axis=0)
    k *= 2
R = (pi[None, None, None, :] @ S)[..., 0, :]
R = R / R.sum(axis=-1, keepdims=True)
r = mx.concatenate([mx.broadcast_to(pi, (1,B,80)), R], axis=0)
q = r.reshape(T,B,5,16).sum(axis=2)
```

Each interval may lose one positive scalar: final row normalization
cancels it. Normalizing individual matrix rows would discard relative
evidence. Use finite positive likelihoods, functional array operations
and ordinary MLX autodiff throughout. Avoid in-place slice writes, host
conversion, detached posteriors and scalar-loss-only custom VJPs. The
scan has logarithmic dependency depth but dense cubic products and a
large backward tape: one `[63,32,80,80]` FP32 array alone is 49.2 MiB.
Use small shapes for this reference.

For the training path prefer parallel examples and state lanes, with
time sequential inside each example as in R75. Start with a functional
MLX loop stacking `r` rows; a fused implementation can return `q` and
save `r,f,z=sum(p)` for a dedicated first-order VJP. Given arbitrary
upstream `dq`, broadcast it over controllers to get `h[t]`. Initialize
`dr[T-1]=h[T-1]`, then for `t=T-2,...,0`:

```
df = dr[t+1] @ A.T
dp = (df - sum_a(df * f[t])) / z[t]
du[t,j] = sum_c (dp * r[t])[16*c+j]
dr[t] = h[t] + dp * tile(u[t],5)
```

Sum `dr[0]` over batch for `dpi`; contract flattened `f.T @ dr[1:]`
over time and batch for `dA` (zero for one row). There is no direct
log-scale derivative here. R75's scalar loss VJP lacks the per-row
`h[t]` injection and cannot supply this gradient. Let MLX accumulate
both branches' gradients into shared weights.

## Required checks before scoring

Extend integrity coverage to the new path and review split isolation,
shifts, learned parameters and scoring before any guarded run. Compare
the loop, scan and any fused path on small positive inputs with arbitrary
`dq`, including gradients for `pi,A,u` and shared logits. Check one row,
odd lengths, independent columns, depths 0/1/2/16, uniform recovery and
finite normalized distributions. Changing `x[t+1:]` must leave `q`, hidden
states and predictions through row `t` unchanged. Compare each row with
the last prediction on its truncated prefix, and gathered full-vocabulary
NLL with `objective` on correctly shifted sequences. Keep held-out data
isolated and MATH-500 excluded. This is a design only; no checks or
benchmarks have been run.
