# CFN R229–236: spending the Field budget

Reproduction note: the MLX-only training worker requires the local lazy
Torch import in `nanochat/srn_backprop.py` (import inside the Torch
conversion helper). The memory figures depend on that separate workspace
change. The worker checks that Torch is absent before fitting. The frozen
comparison worker does load Torch and its RSS is reported separately.

All six screens used 785,104 FP32 coordinates, identical training IDs
and schedule, 4,096 updates and the next 128 batches of shard 0.
Neither checkpoints nor validation scores were used for selection.
Loss is nats/target; lower is better. The independent causal recurrence,
prefix scan, shifted loss, gradients, weight and suffix interventions passed.

| Arm | Change from R228 | NLL | Batches beating R228 |
|---|---|---:|---:|
| R228 | 32 phases, four heads, FFN 368 | 4.120486 | — |
| R229 | separate forget logits initialized from write, FFN 360 | 4.133688 | 47 |
| R230 | clock offsets −2,−1,0,1 by head | 4.136181 | 42 |
| R231 | one residual write correction | 4.098120 | 98 |
| R233 | 48 phases, FFN 352 | 4.067049 | 120 |
| R234 | RMS normalize query before channel softmax | 4.084660 | 106 |

For R231 let K be the causal signed read matrix and L its strictly
lower triangle. The corrected values V−.25 LV yield (K−.25 KL)V.
This single correction uses past uncorrected writes. It is inspired by
fast weights. The separate FalconCompare benchmark implements TII-style
parallel MQA and GELU, with independent input/output tables.

R232 measured squared singular value participation of these read matrices
on the first suffix batch (128 sequence/head instances per layer). For
R228 it was 9.59/10.54/8.24, R233 14.74/12.01/8.55 and R234
13.03/13.64/12.62. R233 last-row squared energy beyond the latest 16
positions was 9.59/13.27/21.40% vs R228 22.64/24.73/20.53%.
Higher participation need not increase distant history use. These describe
coefficient concentration; they cannot establish information recovery.

R235 fused phase, retention and energy prefixes on three learned R228
activation batches (one training batch, three layers). Forward read median
times over 32 alternating blocks of 32 calls were 344/334/336 µs vs
261/254/256 µs fused. All three failed bitwise equality (max absolute
error .00010324); exclude this kernel from training and deployment.

R236 promotes R233 alone. Four FFNs free 4×3×96×16 = 18,432 coefficients
for 3×4×96×16 more projection entries. Each head reads 12 phase channels
and 24 value coordinates. The 16 clock biases repeat three times, changing
their grouping as well. Keep all 48,000 steps, original MLX read, and
compare final weights to R228 RSS for seed 107 and a fresh control at
seed 202. The second seed changes the base initialization; supplemental
decoder and phase draws keep fixed seeds. Intervals resample contiguous
validation blocks, conditional on each pair.

## R236, base seed 107

R233 trained in 643.92 s (152,665 targets/s), sampled training RSS
107.0 MiB, MLX peak 381.14 MiB. Final NPZ SHA-256
`c2d442d5683cf4b48e15a402c0bc9231b904ec7eb30b549294dbba0acc794dc9`.
The 2,635,096-byte CFNL2 archive round-tripped every weight and all
106,168,320 validation probabilities bitwise. Reload BPB 1.845574211.

| Reference | R233 minus reference BPB | Paired 95% interval | Wins / 45 |
|---|---:|---:|---:|
| R228 RSS | −.005129 | [−.011783,+.000356] | 27 |
| R224 | −.010266 | [−.015240,−.005883] | 37 |
| Falcon Mini | −.015138 | [−.021739,−.010087] | 42 |
| Gemma Mini | +.013341 | [+.006511,+.018738] | 5 |

## R236, base seed 202

R228 (r236b) took 611.93 s, sampled RSS 109.4 MiB, MLX peak
361.71 MiB. R233 (r236c) took 644.17 s, sampled RSS 106.6 MiB,
MLX peak 381.16 MiB. Final NPZ SHA-256 in that order:

```
c35723d961d92b7721e977488a5d926e8ae2b7cd0ecbf3e686a3f7f0590acce9
c090757b0ff69c9844c8fd2d5628279bec711d1275cb826e49a20cd08ca58239
```

Both training runs and the separate reload audit passed fresh integrity
gates. Both round trips matched every weight and 106,168,320 validation
probabilities bitwise. R233 CFNL2: 2,635,156 bytes. Audit RSS 443.1 MiB.

| Reference | BPB | R233 (1.852308230) minus reference | Paired 95% interval | Wins / 45 |
|---|---:|---:|---:|---:|
| R228 RSS | 1.852693418 | −.000385 | [−.003736,+.003187] | 24 |
| R224 | 1.855840297 | −.003532 | [−.006955,+.000251] | 31 |
| Falcon Mini | 1.860712116 | −.008404 | [−.012361,−.004771] | 35 |
| Gemma Mini | 1.832233657 | +.020075 | [+.015921,+.024094] | 3 |

Mean BPB across the two base seeds: R233 1.848941, R228 1.851698.
Both paired point estimates favor R233, but both intervals cover zero.
The gain at positions 49–64 was .007281 and .002510 BPB. This exploratory
breakdown cannot identify a mechanism. Falcon and Gemma are each one fixed
checkpoint. The validation split is reused and the block intervals do not
measure seed variability.
