# R83 — shared supervised exits for LastKV

Index the stem by 0 and tied rounds by `r = 1,…,4` during training
or `1,…,D_c` at early exit in chunk `c`.
Write `P[c,r]` for KV projected from that block's normalized input.
Run the long-read residual stream once. At each supervised round `r`,
apply the same output head with that round's short-minus-long correction.
Keep the correction local to the exit; the next round consumes the
uncorrected residual. Publish `H[c] = P[c,D_c]` once.

## Previous chunks at partial depth

For `p = c−1`, use the following extension of the [R81 blend](SRN-r81-causal.md)
when chunk depths differ:

```
I[p,r] = P[p,min(r,D_p)]
Y[p,r] = I[p,r] + g_r (H[p] − I[p,r])
```

This preserves the stem match and uses the previous final pair directly
when `r ≥ D_p`. Older chunks contribute only `H`; current rows read causal
`P[c,r]`. Both windows use the same mapping. If `r < D_p`, even a final
exit can require a real blend, so R82's identity shortcut needs a check.

## Objective and bias

For fixed nonnegative exit weights summing to one per chunk, minimize
`L = (1/N) Σ_c Σ_{t∈c} Σ_r α[c,r] CE(z[t,r], y[t])` over `N` valid tokens.
Sum gradients through the shared stream and all cache uses. Relative to
deepest-only training on this schedule, the loss shift per token is
`Σ_{r<4} α[c,r] (CE_r − CE_4)`, of either sign. Shallow exits also see
history published at the actual earlier depths. Their losses therefore
need not estimate fixed-shallow deployment loss; evaluate that with its
own cache rollout.

## Cost

At uniform depth `D`, with `E` exits, per-chunk work is `S + D B + E A`
for stem, tied block and incremental exit costs `S,B,A`. Separate runs
cost `E S + B Σ_r r + E A` over selected rounds (quadratic block count
for all exits). For `C` chunks of length `m`, live inference KV takes
`O((C+D)m)` pairs: final history plus adjacent depths. Training also
retains backward activations unless recomputed.
