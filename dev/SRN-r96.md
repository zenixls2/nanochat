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
