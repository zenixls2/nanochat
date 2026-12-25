# R60: Exact inference cost for a factorial HMM

**Recommendation.** Start with two 16-state chains. Four chains are feasible
for a single filtering step in terms of state storage, but require 512 times
the transition arithmetic and 256 times the joint message storage at equal
batch and sequence length. Use mode-wise matrix products and their reverse
contractions for exact EM. Checkpoint across time before attempting to cache
all the intermediate tensors. These are analytical estimates, not timings.

## Model and scaled inference

Let \(x_t=(x_{t1},\ldots,x_{tF})\), with mode sizes \(K_i\) and
\(N=\prod_i K_i\). Assume a normalized initial law \(\pi\), row-stochastic
matrices \(A_i\), and

\[
P(x_t=z\mid x_{t-1}=x)=\prod_i A_i[x_i,z_i],\qquad
e_t(z)=P(y_t\mid x_t=z).
\]

The observed likelihood may couple every mode. Even a product prior then
generally gives a correlated posterior. Keeping only the individual marginals
loses information needed by the next update. The optimization below keeps all
\(N\) entries, but never forms the \(N\times N\) transition.

Define \(M_i(A)U\) by unfolding mode \(i\) into columns, multiplying
the resulting \((N/K_i)\times K_i\) matrix on the right by \(A\), and
restoring the axes. Its adjoint is \(M_i(A^\top)\). Different modes commute.
Set \(L=M_F(A_F)\cdots M_1(A_1)\). For a sequence of length \(T\):

\[
p_1=\pi,\quad p_t=L\alpha_{t-1}\ (t>1),\qquad
c_t=\langle e_t,p_t\rangle,\quad \alpha_t=e_t\odot p_t/c_t.
\]

The log likelihood is \(\sum_t\log c_t\). With \(\beta_T=\mathbf 1\),
compute for \(t=T,\ldots,2\)

\[
h_t=e_t\odot\beta_t/c_t,\qquad \beta_{t-1}=L^*h_t,\qquad
\gamma_t=\alpha_t\odot\beta_t .
\]

Use the same marginal formula at \(t=1\). In exact arithmetic
\(\langle p_t,h_t\rangle=1\) for \(t>1\), so no additional normalizer is
needed. For log emissions, subtract the maximum finite log likelihood on
predictive support before exponentiation, use the rescaled emissions and
scales consistently in both passes, and add the shift back to each log
scale. Handle empty support explicitly: an impossible observation has zero
likelihood and undefined conditional counts. For extreme dynamic range use
log-sum-exp contractions; ordinary GEMM cost estimates then no longer apply.

## Transition statistics from partial contractions

For one edge into time \(t\), the posterior over pairs is

\[
\xi_t(x,z)=\alpha_{t-1}(x)h_t(z)\prod_j A_j[x_j,z_j].
\]

Define the forward and reverse intermediates

\[
U_0=\alpha_{t-1},\quad U_i=M_i(A_i)U_{i-1},\qquad
V_F=h_t,\quad V_{i-1}=M_i(A_i^\top)V_i .
\]

Thus \(U_F=p_t\) and \(V_0=\beta_{t-1}\). At cut \(i\), write
\(r=(z_{<i},x_{>i})\). The unfolding of \(U_{i-1}\) has rows \(r\) and
columns \(a=x_i\); that of \(V_i\) has the identical row order and
columns \(b=z_i\). Denote these matrices by \(P_i,Q_i\). Then

\[
\boxed{C_{ti}[a,b]=\sum_{x_i=a,z_i=b}\xi_t(x,z)
=A_i[a,b]\sum_r P_i[r,a]Q_i[r,b]
=\left[A_i\odot(P_i^\top Q_i)\right]_{ab}.}
\]

Indeed, \(P_i\) sums over \(x_{<i}\) with transitions \(j<i\), and \(Q_i\)
sums over \(z_{>i}\) with transitions \(j>i\). Multiplying them restores
every term except the fixed edge \(A_i[a,b]\); summing over \(r\) eliminates
the remaining coordinates. This argument also covers zero transition
entries without division. Equivalently, the matrix product is the derivative
of \(\langle U_F,h_t\rangle\) with respect to the local matrix, holding
both boundary messages fixed.

Accumulate \(C_i=\sum_{t=2}^T C_{ti}\) over independent sequences, skipping
padding and sequence boundaries. For unconstrained maximum likelihood,
normalize each nonempty row; an unvisited row may retain its old parameters.
For tied matrices sum the corresponding counts before normalization.
Each valid edge contributes total mass one per mode, with row and column
sums equal to the mode marginals of \(\gamma_{t-1}\) and \(\gamma_t\).
Emission statistics use \(\gamma_t\) directly and depend on the emission
parameterization.

## Work and memory

Write \(S=N\sum_i K_i\). One forward transition takes \(S\) multiply-adds
(MACs); the backward transition and all count products each cost another
\(S\). With forward cuts saved, the transition part of an E-step costs
\(3(T-1)S\) MACs per sequence, plus elementwise work and reductions.
The count products reuse the reverse sweep; no separate backward pass per
factor is needed. For equal \(K\), a single transition costs \(FK^{F+1}\)
versus \(K^{2F}\) for a dense product.

| Per sequence, per edge unless stated | 2 × 16 | 4 × 16 |
|---|---:|---:|
| Joint states \(N\) | 256 | 65,536 |
| Transition parameters \(FK^2\) | 512 | 1,024 |
| Dense transition, FP32 | 256 KiB | 16 GiB |
| One FP32 joint message | 1 KiB | 256 KiB |
| Forward MACs \(S\) | 8,192 | 4,194,304 |
| E-step MACs with saved cuts | 24,576 | 12,582,912 |
| 1,024 saved FP32 filters per sequence | 1 MiB | 256 MiB |

For batch size \(B\), multiply message storage and work by \(B\).
Counts for shared parameters need only \(\sum_i K_i^2\) accumulated values.
The table excludes emission evaluation: gathering one observed column of
a normalized joint categorical table costs \(O(N)\), but the table itself
has \(N|\mathcal V|\) entries. Computing a fresh softmax over a vocabulary
for every joint state can dominate all transition work. Chunking its
normalizer must still include every class for exact inference.

### What to retain

Storage below counts joint tensors per sequence, excluding model parameters,
scalars, emission caches and requested outputs. Stream marginal statistics;
returning every joint marginal itself requires \(TN\) entries.

* **Filtering only:** two alternating buffers suffice for the transition,
  plus emission and reduction workspace. No time history is required.
* **Save every cut:** retain \(U_0,\ldots,U_{F-1}\) per edge and the last
  filter. Storage is \(F(T-1)+1\) messages plus constant workspace.
* **Save filters only:** rebuild cuts up to \(U_{F-1}\) just before each
  reverse edge. Storage is \(T+O(F)\); extra work per edge is
  \(S-NK_F\). Put the largest mode last to maximize the omitted work if
  layout permits. For equal sizes the total becomes \((4-1/F)S\) per edge.
* **Checkpoint every \(D\) edges:** keep block-start filters. Replay each
  block forward once when visiting it in reverse, saving local cuts, then
  discard the block after passing its left beta to the preceding block.
  This uses about \(\lceil(T-1)/D\rceil+FD+O(1)\) messages and at most
  \(4S\) MACs per edge. Balance the terms at
  \(D\approx\sqrt{(T-1)/F}\), rounded to a legal positive block length.
  For 1,023 edges and four modes, \(D=16\) gives about 128 messages
  (32 MiB per sequence) before workspace. Saving only local filters during
  replay lowers storage to roughly \(\lceil(T-1)/D\rceil+D+O(F)\) at
  another \(S-NK_F\) MACs per edge.

Keep parameters fixed throughout replay. Recompute emissions deterministically
or budget their storage separately. Scales can be saved as \(T\) scalars or
recomputed within each block. A length-one sequence has no transition counts.

## MLX implementation considerations

Use FP32 messages and accumulators as a starting point. For two modes with
state array `[B, K1, K2]`, prediction is `A1.T @ alpha @ A2`; the adjoint
is `A1 @ h @ A2.T`. For four modes keep `[B,16,16,16,16]`. A common MLX
implementation for either case is:

```python
# Pseudocode: mode i is zero-based; axis 0 is batch.
def rows(x, i):
    return mx.moveaxis(x, i + 1, -1).reshape(-1, K[i])

def apply_mode(x, i, a):
    u = mx.moveaxis(x, i + 1, -1)
    return mx.moveaxis((u.reshape(-1, K[i]) @ a).reshape(u.shape), -1, i + 1)

# U contains the saved pre-transition cuts for this edge.
# h includes the inverse scale. All batch rows here are valid edges.
v = h
for i in reversed(range(F)):
    p, q = rows(U[i], i), rows(v, i)
    counts[i] = counts[i] + A[i] * (p.T @ q)
    v = apply_mode(v, i, A[i].T)
beta_prev = v
```

Flattening batch into rows sums counts across sequences sharing the same
matrix. For padded batches mask count contributions and carry messages
unchanged through inactive steps. A transpose followed by reshape can incur
a contiguous copy. Consider rotating the processed mode to the front of the
state axes after each product, consuming modes from last to first and
undoing this order on the reverse sweep. Ensure both count operands use
the same remaining-axis order.

MLX builds lazy graphs. Evaluate live checkpoints, boundary messages and
running statistics with `mx.eval` at bounded intervals and release old
references so deferred work does not retain an entire sequence. `mx.compile`
on a fixed-size block is a candidate for reducing dispatch overhead. Avoid
constructing an outer product per row or a full time-by-state emission
cache. On Apple silicon, small matrix dispatch, layout copies and unified
memory pressure can change the wall-clock ratio substantially. The estimates
above establish arithmetic and storage costs only; no MLX run was performed.
