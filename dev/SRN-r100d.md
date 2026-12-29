# R100-D: lossless LastKV state

Fix R98, model version, positions and chunk boundaries. Each completed
chunk enters its last read with a vector h (32 FP32 words) and belief
b (four FP32 words). Its historical K,V are deterministic functions
of h and position. The final read does not transition b. Store

    C(h,b) = concat(h,b),   D(c) = (c[:32], c[32:]).

This is a word permutation with exact inverse. No normalization, moment
subtraction, reduced precision, probability pruning or learning is needed.
Three independent probabilities suffice over the real simplex, but FP32
rounding and a rounded sum can lose a fourth word. Even (1,2^-40,0,0)
and (1,2^-40,0,2^-60) sum to one in FP32. A lossless decoder must
distinguish them. This guarantee starts at the stored FP32 state.

Replay the identical 16-position projection, normalization and RoPE at
the original offset. If the kernel arithmetic is reproducible, the K,V
match, hence by induction so do all future outputs for any same observed
continuation under the same history reader. Compare separately:

1. Original K,V and learned decoder versus packed state and replay with
   the same decoder (storage only).
2. K,V plus explicit belief versus packed state and replay with explicit
   belief (storage only).
3. Switching from the decoder to explicit belief (a model intervention).

One record is 144 bytes/token vs 256 for original K,V or 272 for K,V,b.
This counts persistent payload, excluding temporary reconstruction and
metadata. No assumption of lower latency. It does not encode post-read
h, intermediate trajectories, or arbitrary unobserved token branches.

## Frozen R98 audit

`scripts.srn_r100d` on MLX FP32, ClimbMix validation 6542, 1,620
64-token sequences, 262,007 bytes. Per-chunk state, recomputed K,V
and all 106,168,320 vocabulary probabilities matched bit for bit within
each pair. The reference K,V arm never stored h or b for history.

|History|Reader|Bytes/token|BPB|
|---|---|---:|---:|
|K,V|decoder|256|2.136145707|
|h,b|decoder|144|2.136145707|
|K,V,b|explicit|272|2.136923330|
|h,b|explicit|144|2.136923330|

Explicit belief costs +0.000778 BPB [0.000504,0.001057], 45 adjacent
block bootstrap. No effect in the first chunk. The historical decoder
was trained end to end, without a target to reconstruct b. Its replacement
needs a separate training comparison. For the decoder alone, h suffices
(128 bytes analytically); the extra four words preserve the actual belief.
Guard, digests, suffix, batch order, decoder isolation, normalization,
Metal/reference and replay checks passed. Sampled worker peak 428.1 MiB.
This is a chunked replay prototype; old chunks are reprojected per new
chunk. No throughput, peak reduction or cross-backend equivalence claim.
