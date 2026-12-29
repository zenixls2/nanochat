# CFN R103: finite precision in the field and unitary path

Design bounds, conditional on the operators below. The baseline is the
[R102 shared boundary](SRN-r102.md): four positive channels, 32 value
coordinates, 16-token inclusive chunks and one final commit per chunk.
Use the actual dimensions and reduction graph when changing these choices.
All comparisons here hold the input features fixed unless specified.

## Positive field: bound the read, including cancellation

For one coordinate write `N = Σ_i Σ_c q_c k_ic v_i`,
`D = Σ_i Σ_c q_c k_ic`, `r = N/D`. Assume nonnegative gates, `D > 0`,
and `|v_i| ≤ V`. Then `|N| ≤ VD`. More generally, if hardware delivers
`|ΔN| ≤ aVD`, `|ΔD| ≤ bD`, `b < 1`, subtraction of the two ratios gives

```
|r_hw - r| ≤ V [a + b + u_div (1+a)] / (1-b).
```

The last term allows one rounded division. For reciprocal followed by
multiply, substitute `(1+e_recip)(1+u_mul)-1` for `u_div`, with a documented
reciprocal error. A near-zero signed numerator can have arbitrarily large
relative error; the absolute bound still applies.

Under round-to-nearest with normal intermediates, no overflow and no
reassociation beyond the specified graph, set `γ_m = mu/(1-mu)` for
`mu < 1`. Expanding the computed expression, each leaf crosses at most
`m` roundings; its coefficient changes by at most `γ_m` relatively.
Summing absolute leaf errors gives `a = γ_mN`, `b = γ_mD`. For mixed
precision use `Π_j (1+u_j)-1` along the worst path, counting every cast
and accumulator store. FP32 accumulation cannot undo a BF16 product cast.

For `B` chunks, balanced reductions of each prefix of at most 16 leaves,
sequential boundary additions starting at zero, and a balanced four-way
read, a conservative count is

```
mN = 1 (kv) + 4 (prefix) + B (boundary) + 1 (q times field) + 2 (read)
mD = mN - 1
```

Each prefix must actually have depth at most four; some parallel scans
have a longer path. Earlier rounds read the immutable boundary, so their
temporary writes add no boundary depth. With FP32 `u = 2^-24`, using
`a=b=γ_mN` and one FP32 divide gives these rounded-up bounds:

| tokens | B | mN | absolute error / V |
|---:|---:|---:|---:|
| 64 | 4 | 12 | 1.50e-6 |
| 4096 | 256 | 264 | 3.16e-5 |
| 65536 | 4096 | 4104 | 4.90e-4 |

At 4096 tokens the same BF16 graph (`u = 2^-8`) already fails `mu < 1`.
Even additions of exactly one can stall at 256 in BF16, 2048 in FP16
and 16777216 in FP32 with ties to even. These are examples for equal
increments; a small channel update can disappear earlier.

## Feature precision and range

If computed gates have componentwise relative errors `e_q,e_k < 1` and
values have absolute error at most `δV`, use

```
g = (1+e_q)(1+e_k)
a = g (1+δ) (1+γ_mN) - 1
b = g       (1+γ_mD) - 1
```

This follows by bounding the gate product perturbation and the value
perturbation separately. For exact softmax of perturbed logits with
infinity error `η`, the probability ratio lies in `[exp(-2η),exp(2η)]`
by bounding both exponential and partition sum. Include exp/reduction
errors separately. A multiplier `1+b_c` with belief in `[0,1]` has
relative error at most the absolute belief error before rounding.
For stochastic belief propagation, `||xT||₁ ≤ ||x||₁` by row sums;
each step adds at most the maximum row L1 transition error for unit
input mass plus the local arithmetic error. Feedback into logits needs
its own sensitivity bound.

* Compute max-shifted softmax, belief updates, products, scans, boundary,
  read and division in FP32. Verify accumulator modes, flush-to-zero,
  approximate math and compiler contraction on the target. Charge TF32
  or reduced-precision projection errors to the input features.
* Positive real softmax does not ensure hardware overlap. For R102 gates
  with query logit spread at most `L`, `min q ≥ exp(-L)/C` and each key
  sums to at least one, hence `D ≥ t exp(-L)/C`. Also `D ≤ 4t` and
  `|S_c| ≤ 2tV` for `S_c = Σ_i k_ic v_i`. Check exponent range for
  products as well. If gates vanish, use absolute errors divided by a
  certified lower bound on D or recompute in wider precision. Flag a
  nonfinite or zero denominator. A floor `max(D,τ)` introduces absolute
  bias at most `V max(0,1-D/τ)` even in exact arithmetic.
* Store contiguous `[C, d+1]` rows, sharing one scan schedule across
  numerator and mass. Tile coordinates in registers; keep only chunk
  totals and local prefixes as needed. A 132-word FP32 field costs 528
  bytes. FP64 boundary or one FP32 compensation word per entry adds
  528 bytes, giving 1824 bytes with the unchanged six-value-vector tail.
  A binary tree of pending chunk totals decreases addition depth to
  `O(log B)` at `O(C(d+1) log B)` storage. Compensation needs its own
  analysis and strict evaluation order.
* For range control store `F_scaled = 2^-s F` and scale **every new
  write** by `2^-s` too. Change exponent and mantissas together; power
  of two scaling is exact within normal range. This preserves the ratio
  but cannot recover lost significant bits. Scaling history alone changes
  the memory law.

## Unitary transport on real hardware

Implement a complex phase as a real two-coordinate rotation
`R(c,s) = [[c,-s],[s,c]]`. For stored coefficients `ĉ,ŝ`, the exact
operator norm error is `ε = hypot(ĉ-c, ŝ-s)` since the difference has
orthogonal equal-length columns. Its gain is `ρ = hypot(ĉ,ŝ)`;
`|ρ-1| ≤ ε`. Unit gain alone allows arbitrary phase error. For angle
error `Δθ`, add `2|sin(Δθ/2)| ≤ |Δθ|` to the coefficient evaluation
error. Bound angle construction before range reduction, especially for
large position indices.

Two rounded products and a sum per output give componentwise error
bounded by `γ₂ |R̂| |x|` (also safe with one FMA per output). Since
`|| |R̂| ||₂ = |ĉ|+|ŝ| ≤ √2ρ`, one application satisfies

```
||fl(R̂x) - Rx||₂ ≤ λ ||x||₂,   λ = ε + √2 ρ γ₂.
```

Take the maximum across disjoint pairs. Exact permutations cost no
rounding. For a sequence of stages or repeated steps, telescoping gives
relative vector error at most `Π_j(1+λ_j)-1` and gain between
`Π_j max(0,1-λ_j)` and `Π_j(1+λ_j)`. For example, assuming correctly
rounded FP32 sine and cosine of the exact angle, `ε ≤ u`, `ρ ≤ 1+u`;
four FP32 stages give error below `9.2e-7`. This assumption requires
verification for device intrinsics. A butterfly with multiple rotation
levels must count each level. A dense unitary implementation can instead
use `λ = ||Û-U||₂ + γ_m || |Û| ||₂` for real matvec depth `m`.

Generate shared angle tables in high precision, normalize each pair there
and round once to FP32. Use both old coordinates before overwriting
either. For dynamic angles include projection and trig errors; periodically
rebuild recursively generated phases from an accurate position reference.
Normalizing a phase table cannot repair accumulated phase drift. Avoid
normalizing the hidden state unless that operation belongs to the model.

## When the field itself rotates

For `F_j = α_j U_j F_{j-1} + W_j`, `0 ≤ α_j ≤ 1`, let `E_j` bound
Frobenius state error and `ξ_j` bound write and addition errors. With
exact decay and transport error `λ_j` as above,

```
E_j ≤ α_j(1+λ_j) E_{j-1} + α_j λ_j ||F_{j-1}||_F + ξ_j.
```

This follows by adding and subtracting exact transport of the computed
state. Include decay rounding in the transport error. If the multiplier
is uniformly at most `p < 1` and the additive terms total at most `A`,
then `E_j ≤ p^j E_0 + A(1-p^j)/(1-p)`. Pure unitary transport offers
no such uniform damping. For a read `qᵀF`, state error contributes at
most `||q||₂ E_j`. Keep positive mass separate if rotating signed values;
rotating the mass channels can destroy positivity and invalidate the
positive-field proof. For signed or complex interference use an explicit
denominator margin and absolute error bounds, never a convex-average
assumption.

These estimates cover local arithmetic. A residual branch of Lipschitz
constant `L` added to a unitary skip can amplify errors by `1+L` per
round; input-dependent rotations also require an angle sensitivity term.
No end-to-end accuracy, throughput or long-stream stability follows from
the skip alone. No tests or benchmarks were run for this note.
