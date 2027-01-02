# R225: six-layer CFN with the local Gemma 4 control's FFN allocation

The local scaled Gemma 4 control has 624,384 FFN weights vs 442,368
in R212/R224, a 41.15% relative increase. Rebuild from scratch with
785,104 independent FP32 coordinates and hidden dimension 96. The source
models and archives are read-only. R224's lossless codec can store the
new weights; use `cfn_exact.unpack` and `scripts.cfn225.predict`, since
`cfn_exact.load` and the tiled decoder assume the R212 topology.

| Component | Parameters |
|---|---:|
| Shared input/output table | 98,304 |
| Five local signed phase layers, each 96 × (64 + 32) | 46,080 |
| Global signed phase layer, 96 × (104 + 40) | 13,824 |
| Five GeGLUs of width 360 and one of width 368 | 624,384 |
| Four RMS gains per layer | 2,304 |
| Learned two-state switch and global clock | 208 |
| Total | 785,104 |

Each source produces q, k, time increment, offset and value. Eight local
or sixteen global phase coordinates give signed cosine weights. Local
layers mask all but the last 16 inputs, inclusive; the last sees all
64 causally. Read normalized first and final layer states through the
same token table, cap logits at 30 and mix using the causal CFN filter.
The two-state route and clock use the budget of Gemma's extra norm gains.
This comparison changes depth, tying, activation, normalization and
context mixing together. It cannot identify an isolated FFN effect.

Seed 107, training cache and BPE hashes as R212, same input order,
48,000 × 32 × 64 targets, R224 flat Adam moments and R212 schedule.
No validation during training. Compare only the reloaded endpoint with
the original R224 and local Gemma4Compare seed107 on shard 6542.
Report both paired BPB differences and marginal 95% bootstrap intervals
on 45 contiguous blocks, without seed uncertainty. This is a reused
development benchmark.

## Fixed endpoint

Both guarded jobs passed their own preflight. R225 ran 1,130.28 s
(86,973 targets/s, 371.7 MiB sampled training worker RSS).
Reloaded BPB on 103,680 targets, 262,007 bytes: R225 1.896084797,
R224 1.855840297, scaled Gemma 4 1.832233657. R225 lost all 45 blocks
against both. R225 minus R224 +0.040245 [0.036554, 0.043997]; minus
Gemma +0.063851 [0.060485, 0.067209]. By 16-position bins the former
gap was +0.032609, +0.041958, +0.041985, +0.044390.
Keep R224. A future depth-only control should preserve the independent
decoder and original lag path before attributing the change to FFN size.

`H22/r22/r225/exits.npz` SHA-256
`eafcc3be19e92dc3f07c38719d2fdcf77dc20ee82a652affb49de38ed33dfbb3`.
`weights.cfnl2` 2,633,350 bytes, SHA-256
`3f8f610937f7a759e3723fe8824853c7442b6424792a1e41e86f1c56292e176f`.
All weight bits and 106,168,320 FP32 probabilities matched the R225 NPZ.
