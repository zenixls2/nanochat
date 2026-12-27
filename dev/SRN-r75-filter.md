# R75 sequence likelihood

`nanochat.srn_r75_filter.sequence_nll(pi, A, u)` accepts an initial row
`[80]`, a shared row transition `[80,80]` and positive site likelihoods
`[T,B,16]` for nonempty time and batch axes. Include the observed gate
factor in `u` once (multiply the post-read sites by `observed[T,B,1]`
when starting from R73). Omit the separate observed log term. A common
site multiplier cancels in the posterior and contributes its log to the
scale. Keep likelihoods and scales representable in FP32; there is no clamp.

For each example start at `r = pi`. At each position form `p[a] =
r[a] * u[t,b,a % 16]`, `c = sum(p)` and `f = p/c`. Advance `r = f @ A`
only between positions. Return `-mean(log(c))` over all positions and
examples. `sequence_nll_reference` uses ordinary MLX differentiation and
is also the fallback outside FP32 on the default Metal GPU.

Each Metal group owns one example. Three 32-lane SIMD groups reduce
80 states with 16 zero lanes. Barriers separate shared writes from reads
and finish reads before the next overwrite. MLX supplies contiguous inputs,
including the transpose in reverse. No example writes another's gradients.

The private first-order VJP saves `r`, `f`, `c`. With scalar cotangent `g`,
set `d = dr_next @ A.T` (zero at the end), then
`dp = (d - dot(d,f) - g/(T*B))/c`. Write `dr = dp * tiled_sites` and
sum `dp*r` across the five controllers for `du`. Reduce `dr[0]` over
examples for `dpi`. One matrix product contracts `f[:-1]` with `dr[1:]`
over time and batch for `dA`, zero for one step.

The three full state arrays including `dr` cost `3*T*B*80*4` bytes
(1.875 MiB at 64 by 32), plus scales, site gradients and MLX workspace.
There is no per-position transition matrix. FP32 reduction order can
change rounding. [R75](SRN-r75.md) checks the scalar training objective
and first derivatives. Arbitrary tape cotangents and second derivatives
are outside this interface.
