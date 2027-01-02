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
