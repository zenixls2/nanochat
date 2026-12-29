# R101 — What can a density matrix save on R98?

Theory only. For frozen decoder-mode inference, first eliminate unused Q
columns on R100-D replay. For routing, exploit the known sum of the four
masses. A quantum tensor network gives an interpretation of the state,
but no additional exact compression follows from that interpretation.

## Cost model and actual graph

Count a length-d dot as 2d FLOPs (d multiply-accumulates), standalone
adds and multiplies as one each. Count forward dense contractions per
sequence; exclude nonlinearities, masks, normalization, RoPE, data movement
and weight preprocessing unless stated. These are algorithmic counts;
compiler elimination, tile rounding and memory traffic can change timing.

In `nanochat/srn_compat.py:forward`, each chunk has L=16 queries, H=4
heads of width 8, N=t+16 keys including the current chunk, and five reads.
Historical c is decoded once from rotated K and shared across reads;
current c equals the incoming b. Four transitions depend on the read
outputs. Only the fifth K,V persist. For one head and read, with J all ones,

    D = exp(tanh(theta)) - J             (entrywise)
    U = (B D) Cᵀ
    A_ij = exp(q_i·k_j / sqrt(8) + bias_ij) (1 + U_ij)
    O_i = sum_j A_ij v_j / sum_j A_ij

Future entries have zero weight. Dense routing costs `32L + 8LN`;
QK and WV together cost `32LN`. For N=16,32,48,64 the sequence totals
are 450,560 routing and 1,638,400 content FLOPs. A truly triangular
kernel replaces LN by `P=Lt+L(L+1)/2` for pair work, saving 120 pairs
per head and read, or 384,000 FLOPs across both paths. Masking a dense
result does not earn this saving. For scale, the width-322 gated FFN
alone costs `64·5·6·32·322 = 19,783,680` dense FLOPs.

## Diagonal density operators and tensor bonds

Represent b by `rho=diag(b)` on two binary sites. For row-stochastic T,
Kraus operators `sqrt(T_ab)|b><a|` (a,b here index basis states) give
`sum K†K=I` and output `diag(b_in T)`. The positive diagonal observable
with entries `M_ac=1+D_ac` on the query/key product has expectation
`b M cᵀ`. This is an expectation, potentially above one. The channel
description holds conditional on the realized T; the coupled recurrent
system is nonlinear. Off-diagonal terms never enter these measurements
and are erased by the channel. A general 4×4 Hermitian density matrix
uses 16 real coordinates before the trace constraint; the diagonal needs
four. Squared amplitudes require normalization and lose no degrees of
freedom relative to storing the probabilities directly.

Reshape b into 2×2. Its exact matrix-product bond dimension is the matrix
rank, generically two (eight raw factor entries versus four direct).
Bond one forces independence, discarding `b11 - p1 p2` where p1,p2 are
the binary marginals. R98's `product` intervention changes the model.
For a two-site matrix-product operator, grouping corresponding query/key
bits yields a 4×4 unfolding of D with generic rank four, hence two cores
of `4χ` entries each; even storage only wins at χ=1. This unfolding rank
differs from ordinary query-versus-key rank. Neither small rank follows
from bounded entries or from low-dimensional transition logits after
softmax. No checkpoint rank is assumed.

## Exact routing contractions

* **Ordinary rank r.** For `D=XYᵀ`, computing both feature tables and
  their dot costs `8r(L+N)+2rLN`. It wins iff
  `r < (32L+8LN)/(8(L+N)+2LN)`: thresholds 3.33 at N=16 and 3.24
  at N=64. With a shared historical table `old @ Y` across five reads,
  the per-read average becomes `8r(2L+t/5)+2rLN`. Full rank still loses.
  Truncating positive singular values is approximate.
* **Simplex coordinates, no rank hypothesis.** Let x,y be the first
  three entries of b,c. Precompute `a=D44`, `p_i=Di4-a`, `q_j=D4j-a`,
  `G_ij=Dij-Di4-D4j+a` for i,j≤3. Then

      U = (a + x·p) + (q + x G)·y.

  Four accumulators initialized from constants take 12 FMAs per query;
  initialize each pair from its query intercept and use three FMAs.
  Cost `24L+6LN`, exactly 25% less routing work, saving 112,640 FLOPs
  per 64 tokens (0.57% of FFN cost alone). With separate bias additions
  cost is `28L+7LN`, still cheaper. A generic four-component GEMM with
  an appended one forfeits the pair saving. Likewise `bT` needs only
  three outputs if subsequent consumers accept simplex coordinates:
  form nine row differences and accumulate nine FMAs starting from row
  four, 27 versus 32 FLOPs per transition. Reconstructing the fourth
  mass adds three operations. This does not remove the 16-way transition
  logit projection or four row softmaxes.

These identities assume exact unit sums. FP32 R98 explicitly computes
`1+bDcᵀ`; replacing one stored mass by a residual or changing reduction
order need not preserve a single bit. Keep all four words for lossless
R100-D state. A separate exact-real option is to use `exp(s-max s)`
times `1+U` before normalization, removing the pair log and adding a
multiply versus the Metal `log` path. The factor lies in `[1/e,e]`
for simplex inputs, so the scaled numerator is bounded by e. This changes
rounding and potentially underflow; FLOPs alone cannot price the log.

## Can a feature density replace the history?

Suppose the content kernel had exact separable width f, including any
position dependence. Tensoring each feature with bM or c gives width
`R=4f`. For a causal scan append each key outer product with `[v,1]`
to an R×9 accumulator and contract the query against it. Per head and
token, accumulation and evaluation cost `36R`; forming the two tensor
features adds `2R` multiplies. Ignore base feature evaluation and common
`bM` work. Against `40m` pair FLOPs at mean visible length m the
break-even is `f < 40m/152`; at m=32.5 this allows at most eight
features. This comparison assumes an already available prefix, with
current keys appended once per read. R98 would also need to build the
committed prefix from final K,V and decoded c, distinct from current b.
Lag bias saturates at 23; a stationary prefix implementation can correct
the most recent 23 positions separately, at additional cost.

Even on a single content coordinate, choose distinct query scalars
`i=0,...,n-1` and keys `sqrt(8) log z_j` for distinct positive z.
The kernel matrix is Vandermonde `z_j^i`, rank n. A past block separated
by ≥23 positions has constant bias, and constant beliefs merely rescale
it. Even 16 such queries against 16 old keys fit the 64-position window.
Thus a universal exact fixed-width feature map cannot meet that threshold.
Row normalization preserves rank. This argument concerns arbitrary
inputs and separable maps; it gives no lower bound for every possible
algorithm or for a particular checkpoint's reachable states. A squared
overlap density kernel or truncated exponential changes the function.

## Replay and BPB

`nanochat/srn_laststate.py:replay` expresses a 32×96 projection and
discards Q. Slice `memory2[:,32:]` first: 4,096 versus 6,144 FLOPs per
restored token, saving 196,608 across `0+16+32+48=96` restores if Q was
actually executed. Replay remains once per chunk, shared across five
reads. Versus stored K,V, packed h,b saves 112 persistent bytes/token
(256→144). Under one ideal historical payload fetch, no temporary spills
and resident weights, the extra KV projection costs `4096/112=36.57`
FLOPs per byte saved. In an additive compute-plus-transfer model it
wins only above that sustained FLOP/s-to-byte/s ratio, before extra
normalization and rotation. Decoder-only h gives 128 bytes and a threshold
of 32. Neither threshold predicts latency under overlapping execution.

Exact-real preservation through every read implies identical mixture
probabilities and zero BPB change in that arithmetic. For observed targets
with reference probabilities p and candidate p′ over B scored bytes,
`ΔBPB = sum log2(p/p′)/B`. A uniform absolute log-probability error ε
in nats gives `|ΔBPB| ≤ tokens·ε/(B ln 2)`. Local kernel errors alone
do not supply ε through recurrent feedback and the two-softmax mixture.
[R100-D](SRN-r100d.md) reports matched decoder replay at 2.136145707
BPB and +0.000778 BPB for replacing the decoder by explicit belief.
Those checks cover the original replay arithmetic only. No new equivalence,
BPB, throughput or integrity tests were run for these proposals.
