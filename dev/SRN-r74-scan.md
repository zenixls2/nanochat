# R74 proposal: fuse the R73 training recurrence in both directions

Start with a custom VJP around **only** the normalized sequence likelihood
in `nanochat/srn_backprop.py:100–112`. Keep `CompiledAdam`, including the
depth-specific compiled update, and differentiate the rest with MLX. The
first candidate is a serial time loop inside each Metal threadgroup, with
parallelism across examples and states. Compare it against `r73fast` at
the actual 64 steps × 32 examples. This is a design review; no new timings
or correctness results.

## Three different dependencies

* `prefix_kernel` already uses parallel inclusive time sums. The input at
  position t is shifted; keep the contribution at t. Dynamic depth rounds
  depend on the preceding h. Positions and examples within a round can run
  together. Round zero has a shared query; later queries vary by position.
* `loss` applies the resulting 16×16 matrices to a column in reverse depth
  order, independently at each position. Keep these matrix-vector products:
  forming products of matrices to parallelize depth costs more. Their VJP
  visits rounds in ascending order; MLX must also include the gradient from
  each matrix's use in the h update.
* The remaining 80-state row filter depends on the preceding position.
  `mx.compile` traces the Python loop for fixed length. The graph contains
  63 dependent forward transitions, plus backward products and reductions.
  Check actual dispatches in a Metal trace before attributing time to them.
  Examples share weights, never state. Successive Adam updates depend on
  updated weights and moments; preserve batch boundaries and depth draws.

## Boundary and exact reverse pass

Use `sequence_nll(pi, A, u) -> scalar`, excluding `-mean(log(observed))`.
Keep the existing construction of A in MLX. `u[T,B,16]` enters after all
reads, before tiling. For state `a=16*k+i`, use `e[t,b,a]=u[t,b,i]`
by indexing. Suppress b below. Initialize `r[0]=pi` for each example:

```
p[t] = r[t] * e[t]
c[t] = sum_a p[t,a]
f[t] = p[t] / c[t]
r[t+1] = f[t] @ A                         # only t < T-1
L = -sum_{t,b} log(c[t,b]) / (T*B)
```

Save r and c. Reconstruct f with the same FP32 operation order. For scalar
upstream cotangent g, take `w=-g/(T*B)`. Walk t from T−1 to 0:

```
d = 0 if t == T-1 else dr[t+1] @ A.T     # cotangent of f[t]
dp = (d - sum_a(d[a]*f[t,a]) + w) / c[t]
du[t,b,i] = sum_k dp[16*k+i] * r[t,16*k+i]
dr[t] = dp * e[t]
```

The subtraction differentiates normalization; w differentiates the log
scale. No terminal transition. Sum `dr[0]` over examples into pi's original
shape. For the shared transition, use one GEMM outside the loop:

```
F = f[:-1].reshape((T-1)*B,80)
R = dr[1:].reshape((T-1)*B,80)
dA = F.T @ R
```

Handle T=1 with zero dA. Return `(dpi,dA,du)` so MLX propagates into both
transition factors, emission denominator, reads and logits. The observed
gate term contributes separately. Keeping the original final combined
mean is also possible: return `log(c)` and use its incoming per-element
cotangent in place of w, with no additional sign or averaging.

## Implementation order

1. **MLX reference VJP.** Use `mx.custom_function` with `.vjp` inside the
   existing `mx.value_and_grad`. Return `(logc,r,c)` from the primitive,
   consume only logc in the loss, and use the saved outputs in the VJP.
   Keep the auxiliary outputs private since this rule assumes zero
   cotangents for them. Build dr in reverse, stack in chronological order,
   and form dA as above. This isolates the effect of consolidating weight
   gradients. No Python `.item()` or `mx.eval()` inside the graph.
2. **Two `mx.fast.metal_kernel` calls plus GEMM.** Use contiguous FP32
   time-major buffers. Dispatch one group per b, 96 threads per group
   on a 32-lane SIMD device. Threads 0–79 own states; padding threads
   contribute zero and participate in every barrier. For reductions use
   `simd_sum`, three shared partials and a final shared scalar. Stage f
   in shared memory, synchronize, then each active destination j accumulates
   `sum_a f[a]*A[a,j]` in registers. Adjacent threads read contiguous
   weights. Synchronize before buffer reuse. Backward stages dr instead,
   using contiguous `A.T` prepared once per batch. Stage `dp*r` for the
   first 16 threads to sum across five controllers. Write dr for GEMM;
   compute F from saved r,c,u in MLX or emit it directly in backward.
   Each full state tape is 640 KiB. Avoid per-example 80×80 atomics.
   Cache kernel objects across depths; specialize by shape. Keep the
   original finite-loss synchronization in `Adam.finish`.
3. **Compare factorized transitions if dense loops dominate.** With
   `A[k,i,l,j]=t[k,i,j]*s[j,k,l]`, stage
   `v[k,j]=sum_i f[k,i]*t[k,i,j]`, then
   `r_next[l,j]=sum_k v[k,j]*s[j,k,l]`. Reverse with
   `dv[k,j]=sum_l dr_next[l,j]*s[j,k,l]` then
   `d[k,i]=sum_j dv[k,j]*t[k,i,j]`. This costs 1,680 versus 6,400
   multiply-adds per transition per direction, with an extra synchronization.
   Pass t,s as primitive arguments in this version. Recompute v,dv in
   batched MLX products across all nonterminal rows and reduce
   `dt[k]=F[:,k,:].T @ dv[:,k,:]` and
   `ds[j]=v[:,:,j].T @ R[:,:,j]` using reshaped `[N,5,16]` tapes.
   Compare total step time including layout conversions. With only 32
   groups, occupancy and barriers may outweigh arithmetic savings.

## When to parallelize time

For the scalar likelihood alone, a balanced reduction of ordered row
operators `M[t]=diag(e[t]) A` (last leaf `diag(e[last])`) is sufficient:
contract the root with pi and a ones column. Normalize each product by
a positive scalar, carrying its log and both child log scales. Differentiate
the normalization and log scales as well as `C=L @ R`:
`dL=dC @ R.T`, `dR=L.T @ dC`. A full prefix tree is unnecessary.
At R73 sizes even one dense leaf level takes 50 MiB, and each general
matrix composition costs about 80 vector transitions. Reserve this for
much longer sequences or evidence of severe underutilization. Independent
chunks initialized from pi would change the loss and cut gradients.

For a separate prefix-read optimization, pack `[key[...,None]*v[...,None,:],
key[...,None]]` along the last axis and try one inclusive cumsum over time.
For `H=N/D`, the adjoints before reverse inclusive scans are `dH/D` and
`-sum_i(dH*H)/D`. Calling their suffix sums U and V respectively gives
`dkey=V+sum_i(U*v)` and `dv=sum_key(U*key)`, with broadcast axes restored.
Prefer native autodiff first. Packing 17 columns can hurt alignment; time
both directions. Preserve the separate query, accept and h gradient paths.

## Acceptance criteria for future work

Before any local run, review and extend the required guarded integrity
coverage for the new forward and VJP paths. Compare against compiled R73
on identical batches, including T=1, T=2, repeated IDs, nonuniform pi,
and production depths 0/7/16. Check individual log scales, arbitrary
upstream cotangents, all parameter gradients, and parameters and both
moments after the existing 7/0/7/16/1 sequence. Retain suffix causality,
split isolation and exported checkpoint replay. Expect FP32 reduction
differences; report maximum absolute and relative errors.

Use the paired 320-update protocol in `scripts/srn_backprop_train.py`,
with `CompiledAdam` as control, alternating run order. Report compilation
and cold total, last-256 throughput, peak Metal memory, and forward plus
backward time by depth. Depth zero isolates the filter from dynamic reads;
depth 16 exposes the remaining read cost. Decide on end-to-end benefit
under the original depth distribution.
