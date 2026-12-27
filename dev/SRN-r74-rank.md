# R74: exact rank structure of R73

Source: `nanochat/srn_backprop.py`, dynamic `read_kernels`, `prefix_kernel`
and `loss`. These are real-arithmetic identities for arbitrary finite
weights with positive probabilities. No checkpoint measurements or tests
were run. Numerical effective rank (e.g. entropy of singular values) depends
on the learned weights and inputs.

## Factor the read, keep the diagonal

At one position and round, write `H` for the 4×16 normalized prefix
accumulator, `q` for the 16×4 queries and `s` for the acceptance vector.
Both `H` and `q` are row stochastic. Cancelling the common factor 1/8 gives

```
d = 7s + q(Hs)
P = diag(1/d) (7I + qH) diag(s)
PX = (7Y + q(HY)) / d,     Y = s * X
```

Scaling and division act on rows. The prefix contribution has rank at most
`min(4, prefix length)` since each observation adds one outer product before
row normalization. `P` itself has **rank 16**: every eigenvalue of `qH`
has modulus at most one, and both diagonal scalings are invertible.
Even a long product of these kernels remains invertible.

Use the same factored multiply for the 32 columns of `h` and the single
column `u` in reverse round order. For `h` the two contractions cost
4,096 multiply-accumulates versus 8,192 for dense `P@h`, excluding scaling,
normalization and kernel construction. Cache `q,H` (128 scalars per
position per round versus 256 for `P`), share `s` across rounds and
recompute `d`, or cache another 16 scalars. This counts explicit kernel
storage only; autodiff may retain other intermediates. Small matrix
dispatch and memory traffic determine actual speed.

The four mixture components have affine dimension at most three:
`qH = 1 H₄ + Σ_{r=1..3} q[:,r] (Hᵣ − H₄)`. This still needs a shared
baseline. Storing three query probabilities per row and fifteen entries
per `H` row takes 108 scalars; reconstruct each omitted entry by subtraction
from one. Likewise the streaming prefix needs four denominators and 60
numerators since each value sums to one. Subtraction can lose small
probabilities in FP32; the full four-component contraction is preferable
for a first implementation.

## What the 32 coordinates expose

Per state, the fast projection has rank eight: its columns span the constant
and gain vectors across eight banks independently for each of four channels.
The drive expansion has rank four. Across 16 states the read uses only

```
M[i,r] = mean_b h[i,b,r]
k[r]   = mean_{i,b} gain[b] h[i,b,r]
```

Query softmax sees 48 row contrasts of `M`; value softmax sees 15 contrasts
of its row means. The four key offsets survive because a common shift at
one position changes its weight relative to other positions in the prefix.
Thus the linear map to relevant logit coordinates has rank **67 of 512**
before prefix normalization (63 + 4, independent because gains vary).
At the first position the key cancels entirely. This count describes
immediate observations, not the dimension required for recurrence.

In particular, before the first `tanh` the impulse matrix has rank at most
four. After it, the eight differently scaled responses need not be
proportional. Even a single channel gives functions `tanh(g_b x)` whose
first eight odd Taylor coefficients form a scaled Vandermonde matrix in
the distinct squared gains. Pooling before the nonlinearity therefore
does not reproduce pooling afterward. Later updates also use `h` directly.
Keep all banks for exact BPTT; fuse the update with reductions or recompute
activations during backward if storage is limiting. The existing fast path
already skips the initial zero-state product and the unused final update.

## Factor the 80-state transition

Reading the reshape in `loss` with source `(a,i)` and destination `(b,j)`
where `a,b < 5` and `i,j < 16` gives

```
A[a,i,b,j] = t[a,i,j] s_transition[j,a,b]
R[a,j] = Σ_i posterior[a,i] t[a,i,j]
prior_next[b,j] = Σ_a R[a,j] s_transition[j,a,b]
```

Here `s_transition` is `w["s"]`, separate from acceptance. This uses
1,280 + 400 = 1,680 multiply-accumulates per sequence step versus 6,400
and avoids forming `A`. Up to index permutations the factors are block
diagonal; invertible blocks give rank 80, possible even with strictly
positive stochastic rows by choosing near-identity blocks. The shared
likelihood allows `prior.reshape(...,5,16) * u[...,None,:]` without
tiling. Keep the joint posterior: mode-dependent transitions generally
prevent closing the recurrence on the 16-state marginal.

Prioritize the factored read for deep runs and broadcasting at all depths.
Evaluate the transition separately because two small serial contractions
may cost more wall time than one dense multiply. All regroupings can change
FP32 rounding; forward and gradient agreement remain unverified.
