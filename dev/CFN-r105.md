# CFN R105: parameter efficiency

Compare six fixed final checkpoints at 48,000 updates of 32 × 64 tokens
from seed 105, in the R104 training order, with the same schedule and
ClimbMix split. No distillation. Reuse the digest-verified shard 0 cache
by a temporary symlink. Validation uses shard 6542 and the original BPE.
The language target is 1.91 BPB within 122,775 trainable parameters.
Report the actual difference to 1.90140438 even if the target is met.
Bootstrap 81 consecutive blocks of 20 validation windows, pairing the
same blocks across models. This quantifies held-out sample variation,
not variation from retraining. Compare joint endpoints to R104 joint
at 1.89804832 with the same paired statistic.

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

## Measurements

Scope changed to preserving R104 width and quality. A/B/C were cancelled.
S finished before cancellation: 2.138061 language BPB, 2.136212 joint,
358/2048 R87, 0/512 groups. See [R106](CFN-r106.md).

| Arm | learned / expanded | train seconds | train kTok/s | language BPB | joint BPB | joint R87 items / groups | transfer items / groups | decode language / joint tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R104 | 539344 / 539344 | 519.45 | 189.3 | 1.901404 | 1.898048 | 428 / 1 | 273 / 0 | 851 / 979 |
| D | 122560 / 155776 | 325.23 | 302.3 | 2.136589 | 2.131684 | 371 / 0 | 86 / 0 | 985 / 900 |
| E | 106432 / 139648 | 328.08 | 299.6 | 2.171760 | 2.168124 | 330 / 0 | 357 / 0 | 1094 / 924 |

All times exclude evaluation, restarts and the additional 3,072 joint
updates. Decode medians vary between runs. Both graph sets have 2048
items and 512 groups. The R104 rerun reproduces group 142 (A/R/A/G).
R104, D and E language endpoints scored zero unrestricted graph items.

| Arm | language ΔBPB 95% | joint ΔBPB 95% | projected rank | K1122 at .004 [95%], ×10⁻⁶ |
|---|---|---|---:|---|
| R104 | reference | reference | 4.985 | 7.339 [−1.124,20.222] |
| D | [.22476,.24656] | [.22284,.24529] | 4.686 | .130 [−1.393,1.762] |
| E | [.26060,.28077] | [.25984,.28112] | 3.495 | −.390 [−3.131,1.661] |

Reducing hidden width 92 → 64 saves 16,128 weights and costs 0.035172
language BPB in these runs. No measured training speed gain. The different
matrix shapes also change the initialization draws after the first FFN.
D retains a projected rank near R104 yet loses 0.235184 BPB. A rank on
two prefixes is a poor basis for assuming redundant weights. All three
K1122 intervals include zero at both scales.

Greedy continuation for `What is the capital of France?`, joint:

* D: ` Answer: There are a lot of the body of the body of the body. These are`
* E: ` Answer: These, the 12, 12, 12, 12, 1`

The fresh guarded suite ran before each job. Coverage for CFN comes
from additional source and data pins, causal and gradient comparisons,
replay, answer interventions, unrestricted scoring fixtures, and cropped
prediction checks. Reused development sets and one seed per configuration
limit generalization claims. No MATH-500, solver or teacher outputs.
