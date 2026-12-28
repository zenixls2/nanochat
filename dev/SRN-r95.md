# R95: scheduling four shared refinements on Apple M3

`srn_wave.py` specializes the R93 no-turn objective for 32 × 64 training. The
KV committed to future chunks depends on inputs to refinement four. Once
these are ready, subsequent chunks can start. The final read uses immutable
depth-one evidence, so all four chunks can share one masked 64 × 64 read.
Earlier rounds reuse per-prefix transposed keys and their sigmoid transform.
The full trajectory is retained for one batched output projection. See
[the propagation bound](SRN-r95-bound.md) and [fusion reverse pass](SRN-r95-fusion.md).

Paired FP32 ClimbMix training screens: identical initial weights, optimizer
schedule, targets, and sampled depth commits. Exclude 96 steps per arm, time
four alternating 96-step blocks per arm, 2,048 labels/update. Single runs;
the rows compare to independent R94 measurements, not to each other.

|arm|R94 tok/s|candidate tok/s|change|
|---|---:|---:|---:|
|wave|136512|139676|+2.32%|
|wave + fused depth VJP|136685|141382|+3.44%|
|also pad FFN to 352|136676|140347|+2.69%|
|instead pack write features with RMSNorm|137215|142023|+3.50%|
|instead use Metal Adam|137334|141971|+3.38%|
|instead BF16 FFN matmuls|135740|132400|−2.46%|

Selected wave + fused depth only. Write packing leaves the 68×8 projection
and sigmoid gate to MLX. Its small apparent advantage does not justify
another kernel. Mixed precision relative gradient L2 error was 0.30–0.31%
on two synthetic commit schedules. Adam required correcting scalar arguments
before it compiled. Each timed run passed weighted path preflight, full and
mixed commit comparisons, suffix causality, likelihood replay and gradient
checks against the reference. Finite fixtures are not a floating-point
equivalence proof. Peak sampled process RSS stayed below 387 MiB in paired
screens; cumulative MLX peak rose from about 141 to 192 MiB in the chosen
run. R94 remains available. No early stopping or hidden path pruning.

Full retrain: 122,775 parameters, initial 3.9571462 BPB, 48,000 updates
(98,304,000 targets). Training intervals totaled 651.19 s (~150,961 tokens/s)
versus 683.35 s for R94, a 4.94% throughput increase. Sampled RSS peaked at
559.4 MiB versus 551.6. Final checkpoint replay gave 2.108340 BPB versus
2.109689 R94 and 2.107484 R93 on the reused 262,007-byte validation sample.
Separate single runs, different FP32 reduction orders and uncontrolled GPU
clocks; the small BPB differences do not establish a quality advantage.
