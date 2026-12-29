# CFN R105: parameter efficiency

Compare six fixed final checkpoints at 48,000 updates of 32 × 64 tokens
from seed 105, in the R104 training order, with the same schedule and
ClimbMix split. No distillation. Reuse the digest-verified shard 0 cache
by a temporary symlink. Validation uses shard 6542 and the original BPE.
The language target is 1.91 BPB within 122,775 trainable parameters.
Report the actual difference to 1.90140438 even if the target is met.
Bootstrap 81 consecutive blocks of 20 validation windows, pairing the
same blocks across models. This quantifies held-out sample variation,
not variation from retraining. Joint results also reference R104 language
in the logs; compare joint point estimates to 1.89804832 separately.

| Arm | width | SwiGLU hidden | embedding rank | lag | gate rank | BPB goal |
|---|---:|---:|---:|---|---:|---:|
| A | 96 | 128 | 48 | 16 | 8 | 1.91 |
| B | 80 | 104 | 48 | 16 | 8 | 1.93 |
| C | 64 | 96 | 40 | 16 | 8 | 1.96 |
| D | 48 | 92 | 32 | 8 | 4 | 2.00 |
| E | 48 | 64 | 32 | 8 | 4 | <2.101276 |
| S | 48 | 92 | 32 | DCT | 4 | 2.00 |

For width d and hidden size h, four independent SwiGLUs cost 12dh.
A rank-r tied embedding costs (1024+d)r. The vocabulary bias costs
1040g at rank g. Each lag map costs 2dl at rank l, or 3d for
diag(a) H diag(b) H diag(c), H the fixed orthonormal DCT-II.
The latter can have full rank with nonzero diagonals but its matrix
entries are coupled. D and S isolate the lag parametrization; D and E
vary hidden width. Other comparisons vary several factors together.
Preserve 16 phase channels, three untied blocks, local suffix length 7
and the exact causal switch. Expanded matrices are deterministic functions
of learned factors and are materialized for decoding. Measure their size
separately. No assumption that fewer parameters imply faster inference.

Run the R104 joint protocol for every arm. Score both stages on unrestricted
R87, wording transfer, 11 fixed greedy prompts, and warm synchronized
batch-one generation (60 repeats, 64-token window recomputed). Compare
250k training and 1k decode tokens/s targets. Use the same full-vocabulary
unique-argmax rule for all four variants. No task switch or decoding mask.

For R104 language and each compact language endpoint, measure weight
spectra and RMS-scaled Jacobian Gram participation ranks on twelve log
odds coordinates (six pairs × two training histories). Compare phase
channel and layer Gram cosines. Estimate connected K1122 under 256
paired Gaussian perturbations and 1,000 paired bootstrap resamples.
These local measurements cannot establish lossless compression.
