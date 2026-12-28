# R94: keep four refinements, reduce dispatch and memory traffic

`scripts.srn_r94` specializes the R93 bounded no-turn trainer. No additional
parameters, depth skipping, precision changes or vocabulary approximations.
The reference remains the scoring and rollback path. The new path is for
first-order FP32 training on MLX Metal with 16-query chunks at the end of
a 16/32/48/64-token prefix. It derives lags from this layout, so do not
use it for arbitrary masks or offsets.

* One SIMD group computes both causal window weights (48,12), their local
  softmaxes and complementary normalized remote reads. Backward combines
  both dot and remote gradients. The two windows have independent bias
  parameters; a row-local lag gradient buffer is summed without atomics.
  See [derivation](SRN-r94-attention.md). The GEMMs remain MLX operations.
* The SwiGLU kernel reads paired channels. For `y = x sigmoid(x) b`, `s =
  sigmoid(x)`, the reverse pass recomputes `s` and returns `g b s (1+x(1-s))`
  and `g x s`. No saved sigmoid tensor.
* At fixed-evidence depths 2–4 skip building unused dynamic read tensors,
  preserving all KV slots for later commits. The no-turn objective excludes
  rotation, retaining the zero optimizer entry. See [cost](SRN-r94-cost.md).

M3 paired observations (tokens/s, separate runs):

| reference | candidate | reference | candidate | ratio |
|---|---|---:|---:|---:|
| R93 | attention + no-turn simplifications | 101194 | 112478 | 1.112 |
| attention | attention + SwiGLU | 109395 | 115178 | 1.053 |
| R93 | combined | 78151 | 103187 | 1.320 |

Each arm starts from identical weights, seed 83 draws and the same training
IDs; discard 96 cold steps then alternate order in four pairs of 96 steps.
Paired combined ratios ranged from 1.14 to 1.70; device throughput shifted
mid-run. Do not multiply the ratios or extrapolate them to a full run.
Guarded training pilot (1024 steps): 15.92 training seconds, 553.7 MiB
sampled worker peak, 138.39 MiB MLX peak, 2.563834129 BPB vs 2.563833987
R93 bounded. Independent reference validation on the same reused slice.
Checks include random VJPs, full gradients, causal suffix changes, likelihood
replay, stream and optimizer round-trip. Agreement is tolerance based.

## Full run

48,000 updates, 98,304,000 targets, 122,775 parameters, four refinements.
Training clock 683.35 s (~143.9k tokens/s), vs bounded R93 935.08 s
(~105.1k), 26.9% less training time. This includes recompilation but not
process replacement, preparation, checkpoints or scoring. The runs were
not simultaneous or frequency controlled. Sampled worker peak 551.6 MiB,
final RSS 354.81 MiB. Five state digests passed across worker replacement.
The reference scorer measured 2.109689 BPB vs R93 2.107484 (+0.002205)
on the reused slice. One run each cannot establish quality equivalence
or isolate the effect of rounding. Keep both checkpoints.
`r94full/exits.npz` SHA256 `290dc182f6737007009583d51c0c406cd004818eacb6c963ac0d48f06d809452`.
