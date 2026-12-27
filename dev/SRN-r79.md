# R79 — separate benchmark bias from predictive gains

[CommonsenseQA audit](SRN-r79-bias.md): Mix always predicted C, the
three comparison models always A. The bundled task accounts for more
than the overall CORE gap. Do not infer superior reasoning from that gap.

## Frozen language-model intervention

On the reused ClimbMix validation slice (103,680 tokens, 262,007 bytes)
using the full R78 Mix checkpoint, lower BPB is better:

| Routing | BPB |
|---|---:|
| Learned | 2.133079 |
| Head A only | 2.769856 |
| Head B only | 3.002392 |
| Half each | 2.214788 |
| Exchange router weights | 2.524924 |

Mean A probability was .504229. Averaging the conditional weighted KL
`r KL(A||P)+(1-r) KL(B||P)` gave .398026 bits/token under the model.
This measures distinguishability of the branches. The observed gain over
equal mixing, .081709 BPB, measures routing utility on actual targets.
Neither identifies semantic roles.

## One projection vs two

The [contraction](SRN-r79-future.md) uses independent conditional routing
in `srn_tilt.py`. There is no recurrent posterior in these runs. Its
shared logits limit the variation of between-head log odds. We fit 122,848
weights by narrowing both SwiGLUs as K grows. The screen used identical
ClimbMix train order, Adam schedule, shifted context, and 1,024 updates
(2,097,152 targets), initial 3.957146 BPB. Only route initialization
varied by seed. Results are short-run comparisons on a reused split.

| K | Seed 79 BPB | Seed 80 BPB | Warm k targets/s |
|---|---:|---:|---:|
| 2 | 2.596927 | 2.597578 | 262–270 |
| 4 | 2.591308 | 2.593664 | 270–271 |
| 8 | 2.596225 | 2.592201 | 274–276 |

All trailed R78 Mix. Retain two dynamic projections. `srn_mix_fast.py`
packs the two projections and uses one Metal SIMD group per 1024-way
log-softmax row. It saves the first-order derivative `one_hot(y)-softmax(z)`.
Inference and checkpoint schema are unchanged. In one matched 1,024-step
reference/fast run, BPB was 2.5808954/2.5808947, warm throughput after
64 updates 220,033/261,668 targets/s (+18.9%), elapsed 9.606/8.219 s.
The fast path also coalesces equivalent depth graphs. This is a combined
speedup on one M3, not an isolated kernel benchmark. Peak sampled RSS
538.3 MiB. No full retrain or change of default.

Fresh guarded integrity runs passed. Coverage includes split and weight
hashes, alternative gold rendering, causality, explicit full-vocabulary
mixture/gradient checks, FP32 fused VJP vs MLX and checkpoint replay.
No test of higher-order derivatives, long-run rounding drift or unseen
benchmark contamination. Continuous-state closure in the theory note
requires keeping the encoder cache; unknown token futures cannot in
general be replaced by an average vector.
