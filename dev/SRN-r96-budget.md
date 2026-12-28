# R96-F: matching a Looped Transformer to R95

Proposal: use a width-32 causal Transformer with one independent stem and
four applications of one shared block. Set the SwiGLU intermediate widths
to **331 and 328**, respectively. This gives **122,775 trainable scalars**
and approximately **532,608 forward matrix FLOPs per token** at length 64.
These are analytical budgets; see SRN-r96.md for timing.

## Architecture and parameter ledger

Use four heads of dimension eight, full causal softmax, bias-free linear
maps, pre-RMSNorm and residual additions around attention and SwiGLU.
Recompute Q/K/V from the current sequence at each application. Use fixed
RoPE and one shared scalar relative bias table: lag zero has fixed bias
zero, positive lags index entries 1 through 23, saturating at 23. Share
the table across heads and blocks. Give each block one learned gain vector
for its attention input RMSNorm; all other RMSNorms are gain-free. The
gain vectors and lag cutoff are budget choices.

For final normalized state `u`, compute `r = sigmoid(u @ route)` and
`z_j = (u @ O_j) @ E.T + gate[x % 16]` for two heads. Predict the mixture
`r softmax(z_1) + (1-r) softmax(z_2)`. Keep R95's vocabulary, token
masking and likelihood convention. This preserves its expensive emission
layer while replacing depth fusion and route transport with a final-state
readout.

| Trainable component | Formula | Scalars |
|---|---:|---:|
| Tied input/output embedding | 1024 × 32 | 32,768 |
| Shared token-conditioned logit bias | 16 × 1024 | 16,384 |
| Two output maps and router | 2 × 32² + 32 | 2,080 |
| Two sets of Q/K/V/O | 2 × 4 × 32² | 8,192 |
| Two SwiGLUs | 3 × 32 × (331 + 328) | 63,264 |
| Attention gains and lag biases | 2 × 32 + 23 | 87 |
| **Total** | | **122,775** |

## Forward compute

Count one multiply-accumulate (MAC) as two FLOPs. Count dense matrix
products including masked entries, excluding lookups, normalization,
rotations, nonlinearities, elementwise operations, reductions and optimizer
work. Use unpadded FP32 R95 `wave` with fused depth aggregation. A tied
matrix costs MACs on every use. In particular both models pay
`H = 2(32² + 32 × 1024) = 67,584` MACs/token for the output projections.

For the Transformer, with width `d`, length `T`, loop count `L` and FFN
widths `s,b`, MACs/token are

```
(1+L)(4d² + 2Td) + 3d(s + Lb) + H + d.
```

Each attention pass pays `Td` for scores and `Td` for weighted values
summed over heads. With `d=32,T=64,L=4`, parameter matching fixes
`s+b=659`; shifting one channel from stem to loop adds 288 MACs/token.
The proposed split costs `40,960 + 157,728 + 67,584 + 32 = 266,304`.

For R95, see `nanochat/srn_wave.py` (`wave`, `refine`, `ffn`),
`srn_lastkv_fast.reads`, `srn_depth_mix.prior` and `srn_paths.transport`.
The matrix ledger per token is:

| R95 operation | MACs/token |
|---|---:|
| Stem lag, QKV, read, SwiGLU | 32² + 32 × 48 + 32² + 96 × 335 = 35,744 |
| Four QKV, radius QK, paired reads, SwiGLU, write and radius output | 4 × (32 × 48 + 4 × 16 + 2 × 32² + 96 × 335 + 68 × 8 + 4 × 32) = 145,920 |
| Depth prior and route transitions | 32 × 4 + 32 × (1 + 3 × 2) = 352 |
| Two emissions after fusion | 67,584 |

The four 16-query chunks average `P=(16+32+48+64)/4=40` keys.
The stem computes an 8-wide dot product and a 32-wide value read;
the extra sigmoid-key product runs only beyond the local window.
The actual learned stem bias has length 48, so only the last chunk
computes the extra product: `40P + 8(64/4) = 1,728`.
Each refinement shares two 8-wide score products across two 32-wide
value reads. Three use chunk prefixes and the fourth uses the full square:
`(2 × 8 + 2 × 32)(3P + 64) = 14,720`. Thus R95 totals **266,048
MACs/token**, or **532,096 FLOPs/token**. The proposed difference is
**+0.096%**. R96 prefix projects queries only for the last three rounds:
`249600 - 3*(32*40 + 4*8) + 48*64 + 4*80*64 = 269216` MACs/token.
The thin variant subtracts `4*96*175 = 67200`. An implementation skipping masked triangles needs a fresh
ledger; for example Transformer `2Td` becomes `(T+1)d`.

## Comparison schedule

Match 32 sequences × 64 targets, 48,000 updates, 98,304,000 targets,
data order, split, optimizer schedule and precision. Always execute all
four loops: R95's sampled commits select history without skipping rounds.
For either model multiply forward FLOPs/token by 2,048 per update and
by 98,304,000 per run. A forward plus backward estimate is roughly three
times forward for matrix products with both gradients. Report measured
throughput and memory separately: chunk dependencies, softmax, fusion,
kernel padding and backward implementations can change runtime materially.
