# R96: parallel prefix ablation

R95 commits a sampled last KV across chunks. Fixing later retrieval to the
first loop input does not remove the dependency of the next stem on that
commit. Here we change the training model explicitly. At each position the
stem attends to stem inputs across the causal prefix. All four refinements
attend to the same projected **first** loop input prefix. Queries, hidden
vectors and write gates continue to change. This replaces 4 chunk stems and
13 refinement calls with 1 stem and 4 calls. Sequence dependencies now run
along depth only. A lower triangular mask makes each 64-token computation
equal to a set of truncated prefix evaluations in exact arithmetic. No
equivalence to the R95 checkpoint is claimed.

Control: tied pre-norm Transformer with four heads, fixed RoPE,
learned relative bias, 331/328 SwiGLU units, tied embeddings and
two-component vocabulary readout as specified in SRN-r96-budget.md. Each
round derives fresh K,V. Measure actual throughput; parameter matching
alone does not imply exact FLOP equality. The narrow pilot drops trailing
hidden channels of the tied FFN only. Width bounds its output subspace
rank by min(width,32); width above 32 tests nonlinear feature count and
does not impose a smaller linear rank.

## M3 training screen

After 64 warm-up steps time 256 full updates on the same ClimbMix stream.
Each arm passed weight intervention, suffix causality, normalization, and
observed-token gradient checks against full probability scoring. Depth
probes repeat the last representation for unused output slots to retain
four-slot projection cost. Times measure the full update, not isolated GPU
kernel times. Subtracting adjacent rows includes scheduling and clock noise.

|Arm|Parameters|ms/update|tokens/s|
|---|---:|---:|---:|
|Prefix 1|122757|7.182|285139|
|Prefix 2|122757|7.872|260155|
|Prefix 3|122757|9.671|211758|
|Prefix 4|122757|11.347|180488|
|Prefix 4, recurrent FFN 160|105957|9.494|215715|
|Looped Transformer 4|122775|11.064|185107|

The loop depth is still sequential. A persistent kernel spanning every
token and all refinements would need global synchronization for fresh
cross-token KV. The fixed anchor variant permits per-token work after the
stem, but a full tied SwiGLU has 32,160 FP32 weights (125.6 KiB) before
attention or activations. It cannot be staged in a 32 KiB threadgroup.
Keep MLX GEMMs and R95's Metal VJPs; no persistent-kernel speedup claimed.
See [dependency analysis](SRN-r96-parallel.md) and [matrix budget](SRN-r96-budget.md).

## Paired comparison protocol

`scripts/srn_r96_paired.py` takes SHA-pinned final checkpoints in R95,
prefix, transformer, thin order. Compare bits on the identical 1,620
validation windows, aggregating by actual decoded bytes. Resample 45
contiguous blocks of 36 windows 10,000 times with the same indices for
both arms, recomputing each ratio. Report percentile intervals, block
wins and separate BPB differences for positions 1–16, 17–32, 33–48 and
49–64. This measures sensitivity to the sampled text, not to random
training seeds; blocks can cross document boundaries. These are reused
validation data, not a new test set.

Also apply parallel-prefix attention to **frozen R95 weights**. The first
16 positions have no cross-chunk context, so serve as a negative control.
Later changes include both altered stem and first-refinement history.
This intervention isolates the immediate effect of changing history;
retraining can compensate and needs a separate comparison.

## Complete runs

All started at 3.9571462 BPB and used 48,000 × 2,048 targets. Training
intervals exclude scoring and preparation. Same initial BPB does not mean
all internal tensors match. One seed each, clocks not controlled.

|Model|Seconds|k tokens/s|Sampled RSS MiB|BPB|Delta vs R95, 95% paired interval|
|---|---:|---:|---:|---:|---|
|R95|651.19|151.0|559.4|2.1083395|reference|
|Prefix|528.50|186.0|528.2|2.1127469|+.004407 [−.000476, .009615]|
|Looped Transformer|538.00|182.7|513.4|2.1012756|−.007064 [−.012861, −.001451]|
|Thin|436.78|225.1|523.1|2.1367731|+.028434 [.023688, .032894]|

The Transformer improved 29/45 blocks vs R95. Prefix minus Transformer
was +.011471 [.006295,.016987]; thin minus prefix +.024026 [.019225,.028755].
With R95 frozen, switching history added .000348 [.000090,.000599] BPB;
position deltas were approximately 0, +.000050, −.000013, +.001354.
The effect concentrates at the end, without a monotone trend. The larger
independently retrained gap is not attributable solely to history retrieval.
This 64-token comparison measures language likelihood, not reasoning accuracy.
All checks and SHA-pinned replay passed. The first attempt stopped before
scoring at step 64 due to a legacy assertion on the removed turn parameter;
the fresh runs assert its absence.
