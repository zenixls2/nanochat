# R97 recoverable exit: FP32 stability

Analytic bounds for the optional [exit construction](SRN-r97-joint.md).
Use row vectors, Euclidean norms and induced matrix norms. Store raw
`V=h`. Write `s=RMSNorm(h) Wk`, `p=(x,y,c)=phi(b)`, `k=s+pU`,
`K=kR_t`, where `R_t` is the absolute-position RoPE rotation and
`U Uᵀ=I₃`. Fix `U` to three distinct coordinate rows of `I₃₂` for
exact FP32 injection and extraction by indexing. Decode in this order:

    p_hat = (unrotate(K,t) - recompute_s(V)) Uᵀ
    b_hat = (1-x_hat-y_hat+c_hat, y_hat-c_hat, x_hat-c_hat, c_hat)

Rotation and the embedding have condition number one on their ranges.
The subtraction has relative sensitivity up to `(‖k‖+‖s‖)/‖p‖` for
equal relative input perturbations. At `p=0` use absolute error only.

## Forward error

Take `s,p` as the FP32 inputs to cache assembly. Assume nearest rounding,
normal nonzero intermediates, no overflow, FP32 products and accumulation.
Let `u=2⁻²⁴`, `γ_n=nu/(1-nu)`, `H=‖s‖+√3` since `‖p‖≤√3`.
For each sine/cosine pair let `a` bound its Euclidean error relative to
the exact pair **in absolute units**, including angle formation. Each
two-product rotation then has operator error bounded per input norm by
`ρ=a+√2 γ₂(1+a)` (absolute coefficient matrix norm at most `√2(1+a)`).
Disjoint pairs take the maximum bound. With key storage error `e_K`
in rotated coordinates and hidden replay discrepancy `d=‖s_replay-s‖`,

    E = [(1+ρ)²(1+u)-1] H + (1+ρ) ‖e_K‖
    ‖p_hat-p‖ ≤ (1+u)(E+d) + u‖p‖.

The first line compounds one rounded add and two rotations. The second
uses the rounded subtraction and a norm-one gather. For identical tables
in both directions, replace `(1+ρ)²-1` by `max|cos²+sin²-1| + 2mr+r²`,
where `m` is the largest stored pair norm and `r=√2 γ₂ m`: transpose
times forward scales each pair by its squared norm. Thus even a shared
phase error cancels in recovery, though it can still distort attention.
For `a≤u`, `d=e_K=0`, the bound is below `6×10⁻⁷ H` (conditional,
not measured). Exact mass conversion amplifies by at most `√7` by the
Jacobian Frobenius norm; sequential FP32 conversion adds at most
`γ₃ √(A²+(|y_hat|+|c_hat|)²+(|x_hat|+|c_hat|)²)` with
`A=1+|x_hat|+|y_hat|+|c_hat|`. Add any upstream moment error separately.

## Failure cases

- Replay is exact only with identical inputs, weights, normalization
  epsilon, kernels and reduction order. For raw value error `δh`, plain
  RMSNorm with positive epsilon contributes at most
  `‖δh‖ ‖Wk‖/√epsilon` to `d` before arithmetic errors (fold gains into
  `Wk`). Zero epsilon is singular at zero. Normalized V loses scale.
- FP32 subtraction cannot restore bits lost during addition: at `s_i=2²⁴`,
  adding one rounds back to `s_i` under ties-to-even. Reduced precision
  caches, autocast, TF32, underflow or nonfinite values need separate
  accounting. Dense stored U adds Gram defect `‖p‖ ‖UUᵀ-I‖` and both
  matrix-product rounding errors; the gather bound assumes coordinate U.
- Match head layout, position offset, frequency scaling and table version.
  Undo RoPE once. A wrong inverse can leave error up to `2‖k‖` even
  with exact rotations. Scaled nonorthogonal rotations require a true inverse.
- Near simplex faces tiny masses can turn negative. Report raw errors and
  violations before any Euclidean simplex projection. If incoming masses
  sum to `1+δ`, the unit-sum formula already shifts `b00` by `-δ`.
  These bounds concern one cache decode, not accumulated model dynamics.
