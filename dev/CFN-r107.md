# CFN R107: 122,144 independent scalars

Compare the reloaded step 48,000 endpoint to LT's 2.1012755931671285
BPB. The stretch goal is 1.92. Shard 0, BPE1024, 32 x 64, 98,304,000
targets, validation shard 6542 (103,680 targets / 262,007 bytes).
No graph training or additional language updates. Seed 107, Adam peak
0.005 (half the R93 schedule). The validation sets are reused for
development; no checkpoint selection within a run.

R107 keeps 96 channels. Eight groups each consume 12 input coordinates.
At layer i the input to lag, field projection and SwiGLU is permuted
i times by the 8 x 12 transpose shuffle. Residual coordinates stay fixed.
For a 12 x 12 map in each group the parameter count falls from 9216 to
1152. The rank of a block diagonal is the sum of its block ranks; an
invertible permutation preserves it. This does not give arbitrary dense
mixing. The tied embedding factorization limits each branch's pre-bias
logit matrix to rank 40.

| Weights | FP32 scalars |
|---|---:|
| Shared embedding and projection | 44,800 |
| Factored vocabulary bias | 5,200 |
| Four grouped SwiGLUs, 48 hidden per group | 55,296 |
| Lag projections | 4,608 |
| Three phase-field projections and readouts | 9,216 |
| Two output projections | 2,304 |
| Five diagonal lags, clocks and route | 720 |
| Total | 122,144 |

MLX materializes 686,800 entries including zeros and factor products.
Dense multiply costs apply. The FP64 NumPy check uses independent
grouped einsums, direct phase differences and probability-space Bayes
updates. Compare all 1024 probabilities on two synthetic length-64
sequences per snapshot. Check gradients against explicit prefix scans,
future-token interventions, replay and data hashes before training.
For paired evaluation use 45 contiguous blocks of 36 windows and
10,000 bootstrap draws, preserving the byte denominator. This interval
measures sampling variation on this corpus only. Also report R87 and
frozen phase removal separately.
