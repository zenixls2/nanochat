# R91: a scalar carried across depth

[R90](SRN-r90.md) scored 2.111461 BPB intact and 2.112484 with both
answer scalars replaced by training means, versus 13.494896 when zeroed.
The large zeroing penalty mostly measures reliance on an offset. Can a
separate state retain useful token differences as the vector norm grows?

## Proposed mechanism

For each token initialize once from the incoming vector, then carry
the scalar through recurrent rounds:

```
r_t = sqrt(mean(h_t²) + ε)
u_t = h_t / r_t
s_0 = log r_0
s_{t+1} = s_t + g(u_t)
```

Use a shared learned projection for `g`, with no tanh on the state or
increment. Use only directions available at the write, respecting the
causal mask. Read `s_t` alongside `u_t` at the corresponding depth.
After initialization `s` records accumulated writes; it need not equal
the current log RMS. Two histories with identical final directions can
therefore give different answers. A scalar sum can also cancel, drift,
or count rounds when the same evidence is read repeatedly.

## What survives differentiation?

Subtracting a fixed training mean changes the offset and leaves the
derivative unchanged. Batch centering couples examples and sequence
centering can leak future tokens. Even centered `log r_t` has gradient
`h_t / (d r_t²)` of norm approximately `1/(sqrt(d) r_t)` at large RMS.
R90's tanh adds a further factor `(1−tanh²(log r_t/4))/4`.

Holding directions fixed, each earlier write reaches the final scalar
with derivative one. This bypasses repeated norm estimates. The initial
log RMS still has the gradient above, and new writes through `u_t` still
see tangential gain `1/r_t` and radial gain `ε/r_t³`. If scalar reads
alter attention, feedback paths can reinforce or cancel the direct path.
Neither the full Jacobian nor the loss gradient is guaranteed to persist.

## Discriminating controls

- Retrain matched runs with a learned constant per site/depth, current
  unsquashed log RMS, carried initialization alone, innovations alone,
  and both. Match reads, damping, stream and budget across seeds.
- At fixed weights replace initialization and writes separately by
  training means, preserving depth and view. Cross Q, K and answer
  interventions. Compare local replay with cache rebuilt from reset
  for full rollouts. Zeroing separately measures loss of the offset.
- Report per-depth means, spread, paired relevant and irrelevant edit
  effects, gradients to individual writes, held-out BPB and strict
  transfer. Persistent variation alone could reflect nuisance features;
  look for selective edit effects and gains over the matched controls.

Proposal only; no R91 measurements.
