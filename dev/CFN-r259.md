# CFN against Gemma 4 Mini: content and signed phase reads

The baseline is the local `Gemma4Compare` text decoder trained from
scratch. Compare the last update at 785,104 trainable FP32 scalars, seed
107, 48,000 batches of 32 × 64, BPE1024, identical ClimbMix shard 0
stream. Use the historical 103,680-token shard 6542 development split.
The reference is 1.832233657 BPB. The stretch goal is ≤1.8.

## R259

Starting with the exact R233 parameter layout and initialization, form
two read kernels per head from the same projections. If S is the
selectively decayed signed phase kernel and N is row RMS normalization
with epsilon 1e-5, compute

    H = [S + 0.5 softmax_causal(N(Q) N(K)^T)] V.

The extra term uses the raw projections before the phase branch applies
its softmax and sigmoid. With 12 channels per head its raw logits are
bounded by ±12 by Cauchy–Schwarz. Its positive weights sum to 0.5,
allowing a selective content read even if different phases cancel.
The signed term, local neural seven-gram, and causal posterior filter
remain active. This is a hybrid with attention; the added read requires
access to earlier keys and values. The implementation uses one final
value contraction, and the reference independently loops over prefixes.

Before fitting, compare the direct recurrence, scan, gradients, shifted
loss, weight intervention and causal cuts. After reload, require exact
CFNL2 round trip of both weights and validation probabilities, verify
the two frozen baselines and compare paired 36-window blocks. The
bootstrap covers variation across blocks, conditional on these runs.

Time a batch of one on seven rotating prompts, 24 greedy tokens each,
four warmup rounds and 60 alternating pairs. Both use the complete
64-position recomputation, no KV cache, compiled MLX, unrestricted
argmax and final host transfer. Check every continuation by replay and
the first prediction against a cropped prefix. Timing variability does
not include retraining or hardware differences. Report RSS and MLX peak
allocations separately on unified memory; the training workers differ
in their imports and optimizer implementations.

The separate cache benchmark uses 16-position tiles for both models.
Gemma keeps normalized V and rotated K, with at most 15 previous positions
read by a local tile. CFN keeps earlier Field projections, lag inputs,
mixture probabilities and logits; a Metal kernel computes the phase
prefix. Neither method is a one-row incremental decoder. Require a full
validation-distribution comparison (max TV below 1e-4), count top-1
changes and verify the generated tokens against each model's uncached
predictions. The extra program excludes prompt encoding and includes
prefill within each generation call.

## R259 results and R260 cached comparison

Training took 813.075 s (120,904 targets/s), with sampled RSS 118.4 MiB
and MLX peak 385.68 MiB. The reference used 1,236.28 s, 79,516 targets/s,
357.5 MiB and 482.0 MiB. Final NPZ SHA-256:
`52e3bd48e239ef1f588ebeff179d9b0fe5e704667413736856b25744401cf250`.
The 2,634,598-byte CFNL2 archive restored every weight and all 106,168,320
validation probabilities bitwise. BPB was 1.852216980. Differences:

| Control | R259 minus control | 95% paired interval | Blocks won / 45 |
|---|---:|---:|---:|
| Gemma | +0.019983 | +0.016138 to +0.023750 | 3 |
| R233 | +0.006643 | +0.002347 to +0.011584 | 15 |
| R224 | −0.003623 | −0.007029 to +0.000070 | 29 |

| Generation | Gemma tok/s | R259 tok/s | Median paired ratio (95%) |
|---|---:|---:|---:|
| Full | 1191.29 | 1577.72 | 1.317 (1.305–1.350) |
| Tiled | 1244.36 | 1977.54 | 1.590 (1.569–1.613) |

Both timings favored CFN in 60/60 pairs. Both passed greedy replay.
Cached max TV was 2.865e-6 for Gemma and 3.766e-6 for CFN, with 0 and 3
top-1 changes respectively. A second guarded run reproduced the three
changes (largest probability margin 2.236e-7) and a 1.584 ratio.
Use R233 as the quality baseline going forward.

## R261 screen and R262 training

For a residual vector d use 0.35 d / sqrt(mean(d²) + 1e-5). Its RMS
is at most 0.35, which limits each branch's contribution to the hidden
state. This gives no bound on the optimizer step. Apply it to the four
FFN outputs and each of the three sums of lag and phase projections.
All arms started from identical R233 weights. After 4,096 updates the
next 128 shard-0 batches gave NLL 4.097876 for R233, 4.054684 for all
seven branches (111 wins), 4.140601 for phase projection alone (14).
R262 starts fresh from the R233 initialization with all seven normalized.

## R262 locked endpoint

NPZ `e0672e9ba080d68453056b7f224ede17c10f342ea5c00720c69312708d83992b`;
CFNL2 2,634,399 bytes, all weights and 106,168,320 probabilities bitwise
equal on restoration. Training: 721.329 s, 136,282 targets/s, RSS 109.3
MiB, MLX peak 414.46 MiB. BPB 1.838563764; paired differences:

| Control | R262 minus control | 95% paired interval | Blocks won / 45 |
|---|---:|---:|---:|
| Gemma | +0.006330 | +0.001500 to +0.010844 | 13 |
| R233 | −0.007010 | −0.010891 to −0.002899 | 32 |
| R224 | −0.017277 | −0.021067 to −0.013675 | 40 |

Full Gemma/CFN 1149.72/1595.56 tok/s, paired ratio 1.367
(1.349–1.410). Tiled 1246.93/2088.87 tok/s, ratio 1.669
(1.639–1.683). Each won 60/60 for CFN. Max TV 2.865e-6/4.256e-6,
zero changes of top-1 for both models, all prompt replays passed.

P0: For embedding E and independent decoder D use D' = D + a E.
At initialization both output maps are zero, preserving predictions.
The embedding gradient gains a times the decoder gradient. This is an
invertible reparameterization, with no capacity gain. The sum can be
formed once after loading. Compare a = 0, 0.25 and 1 on shard 0.

R263 screen NLL: 4.047978, 4.088774 (10/128 wins), 4.152576 (1/128).
Reject both couplings. R264 varies the gain on the initial local sum,
before the first FFN. Halving the sum approximately doubles the relative
size of each bounded residual; doubling the sum has the opposite effect.

R264 screen NLL at gain 1, 0.5, 2: 4.033954, 4.069209 (11/128 wins),
4.020703 (82/128). R265 uses gain 2 from a fresh initialization.
The 0.013251 improvement is smaller than the 0.014024 difference between
the R263 and R264 control runs. Treat the screen as exploratory.

## R265 outcome

Final checkpoint `f9fea0c944cc3cbf3e9978f7bea00fe53d60a35a83851cda4bab3b58e04fce58`.
685.682 s, 143,367 targets/s, RSS 110.2 MiB, MLX peak 414.54 MiB.
CFNL2 2,634,087 bytes, exact weights and probabilities. BPB 1.847674274,
+0.009111 vs R262 (95% 0.005540–0.012692), +0.015441 vs Gemma
(0.009407–0.020529). Reject gain 2. Full Gemma/CFN 1217/1666 tok/s,
ratio 1.369 (1.357–1.376); tiled 1299/2194, ratio 1.688 (1.673–1.699).
Both 60/60. Tiled CFN max TV 1.240e-5, zero top-1 changes.

## R266 shorter second moment

Keep the R262 model, initialization, schedule and batch sequence. Change
Adam beta2 from .999 to .95 with matching bias correction. Its squared
gradient half-life falls from 693 to 13.5 steps. This may also increase
sensitivity to the most recent batches. For normalized geometric weights
u and v of the first and second moments, Cauchy–Schwarz bounds the
absolute coordinate update by learning rate times sqrt(sum(u²/v)).
The worker checks the finite geometric series at all 48,000 steps
(real arithmetic bound below 0.00373), compares the optimizer against
NumPy for 64 synthetic steps, and samples actual FP32 changes. This
does not establish order invariance. Compare with R262 to isolate the
optimizer change, subject to training variability.

R266 endpoint `966129432be7d235a0318bd5f5c55b2594171ba8b886b9f77e8cf493c74ddb4f`.
685.398 s, 143,426 targets/s, RSS 109.0 MiB, MLX peak 414.46 MiB.
Maximum over 48 sampled updates 0.003607035 (step 2048). CFNL2
2,627,993 bytes, exact weights and probabilities. BPB 1.869299623,
+0.030736 vs R262 (95% 0.024102–0.038438), +0.037066 vs Gemma
(0.031450–0.043088). Full Gemma/CFN 1226/1683 tok/s, paired 1.365
(1.359–1.380), tiled 1305/2221, 1.698 (1.691–1.706). Both 60/60.
Max CFN TV 1.297e-5, zero top-1 changes. Reject beta2 .95.

## R267 serial lag

Restore R262 Adam. Let N be RMS normalization, P the projected phase
read and L the learnable lag matrix. Replace the joint residual by

    z[t] = h[t] + .25 N(P[t])
    h'[t] = z[t] + .25 N(N(z[t-1]) L)

with a zero boundary. Each position can use the previous position's
phase result within this block. Both operations parallelize across
time. For uncorrelated increments the combined RMS is approximately
0.354; correlation can change it. The cache keeps the normalized
post-phase vector and the original input projection. Intervene on the
last lag matrix and require position zero unchanged and later rows
affected, in addition to the usual causal cuts and scan comparisons.

R267 endpoint `3f0f5e8183975c19263c2eee6576469c8d0658aba15153f1c6f04e9f9f49f559`.
698.657 s, 140,704 targets/s, RSS 109.9 MiB, MLX peak 399.16 MiB.
CFNL2 2,634,420 bytes, bitwise equality of weights and all 106,168,320
probabilities. BPB 1.843967128, +0.005403 vs R262 (95% 0.001297–0.009738),
+0.011733 vs Gemma (0.007697–0.015745). Full Gemma/CFN 1216/1628
tok/s, paired 1.334 (1.316–1.342), tiled 1311/2003, 1.519
(1.511–1.527), 60/60 each. Maximum CFN TV 6.16e-6, zero top-1
changes. Retain the joint residual.

## R268 six heads

Regroup the same R262 projections and tiled clock biases into six
groups of eight phase coordinates and sixteen value coordinates.
This produces six independently weighted history kernels per layer.
The two matrix products still use 96 real sine/cosine components and
96 value components in total, but the triangular scores take 50% more
space. The per-head softmax now competes over eight channels. Compare
to an explicit signed recurrence, reconstruct from six traced kernels,
and require regrouping back to four heads to change the read.

R268 endpoint `a2324d55e070170c521e017a6ebb3141a1f81bf5bde0b2ef4cbaf0981398f5f4`.
715.316 s, 137,427 targets/s, sampled RSS 114.7 MiB, MLX peak 421.87 MiB.
CFNL2 2,634,254 bytes; exact weights and all 106,168,320 probabilities.
BPB 1.842585803, +0.004022 vs R262 (95% 0.000897–0.007021),
+0.010352 vs Gemma (0.005945–0.014551). Full Gemma/CFN 1219/1682
tok/s, paired 1.375 (1.364–1.384); tiled 1310/2209, 1.683
(1.671–1.690). Both 60/60. CFN max TV 7.87e-6, zero top-1 changes.

## R269 multi-rate clocks

Keep R262 and multiply accumulated phase in head j by 2^(-j),
j=0,1,2,3. The relative angle from the clock over a span of L tokens
is bounded by 3.12 L / 2^j. This limits oscillation in the slower
heads while leaving the learned query offset and retention unchanged.
It does not guarantee long memory. Check against a recurrence scaling
each increment, reconstruct the traced read and intervene on the rates.

R269 endpoint `aa7eb8f43af2806388202bcc5138b60ed2f21155ed9eccb73474a1d666432a59`.
684.020 s, 143,715 targets/s, sampled RSS 110.1 MiB, MLX peak 385.75 MiB.
CFNL2 2,634,441 bytes; exact weights and all 106,168,320 probabilities.
BPB 1.839184571, +0.000621 vs R262 (95% −0.002686 to +0.003971),
+0.006951 vs Gemma (+0.001448 to +0.011827). The last two 16-position
groups both had higher BPB than R262. Full Gemma/CFN 1214/1657
tok/s, paired 1.362 (1.351–1.368); tiled 1299/2195, 1.683
(1.678–1.695). Both 60/60. CFN max TV 3.69e-6, zero top-1 changes.

## R270 local vocabulary bias

Keep R262's 16 × 1024 shared bias table G and replace the input token
modulo 16 lookup by `[1, local[:15]] G / 4`. The normalized local
branch uses only the last seven inputs. If each selected feature has
second moment one, the expected squared coefficient norm equals one,
matching the one-hot lookup. Check the affine form independently with
a synthetic nonzero table, both logits, gradient and gate intervention.

R270 endpoint `d5448b2aee30d85f826b4ae18c4d7dd4648bc38e5b102808a4c9ce641a3e6e1b`.
678.564 s, 144,871 targets/s, sampled RSS 109.4 MiB (process high
water 113.61), MLX peak 384.36 MiB. CFNL2 2,633,471 bytes, bitwise
weight and full probability replay. BPB 1.842264351, +0.003701 vs R262
(95% +0.000062 to +0.007641), +0.010031 vs Gemma (+0.005747 to
+0.014282). All four position groups regressed vs R262. Full Gemma/CFN
1225/1702 tok/s, paired 1.392 (1.376–1.398); tiled 1301/2200, 1.688
(1.679–1.691). Both 60/60. CFN max TV 5.04e-6, zero top-1 changes.

## R271 phase read gain

Use the R262 raw initialization and compute 0.35 RMSNorm(L + 4H)
in the three Field blocks, where L is the previous-token projection
and H is the projected phase read. Under independent uniform phase
differences and uniform query weights, the sum of squared coefficients
averages 12 × (1/12)² × 1/2 = 1/24 before retention and projection.
This motivates testing a larger history contribution. Correlations and
learned weights can invalidate the approximation. Fold the gain into
the three read matrices during decoding, including during training;
this also scales the effective read-matrix updates. Verify unchanged
raw weights, exact scaling, prediction intervention and scan gradients.

R271 endpoint `8e9c477910ed9e2ec19d9fbec6768fd8de91533060713d104bf940ef06ff26bb`.
674.233 s, 145,801 targets/s, sampled RSS 109.6 MiB, MLX peak 383.25 MiB.
CFNL2 2,634,318 bytes; weights and all probabilities replayed exactly.
BPB 1.839847736, +0.001284 vs R262 (95% −0.002380 to +0.004704),
+0.007614 vs Gemma (+0.001602 to +0.012853). The last two position
groups lost 0.003175 and 0.002936 vs R262. Gemma/CFN full 1223/1675
tok/s, paired 1.367 (1.359–1.377); tiled 1315/2214, 1.687
(1.679–1.692), both 60/60. CFN max TV 7.11e-6, zero top-1 changes.

## R272 depth at equal parameter count

Return to R262 gains. One additional independent Field costs
96 × (288 + 96 + 96) = 46,080 parameters for source, read and lag,
exactly 160 gated FFN channels. Use 224 local and 4 × 256 Field FFN
channels instead of 4 × 352. Split 48 clock biases into four sets of
12; heads within each layer share biases but project separate logical
time increments. The new matrices use independent normal draws with
standard deviations from the corresponding untrained third block.
This changes depth, widths and clock grouping together. Check each
fourth-block output by ablation and all four clock gradients. Cache
two tensors per Field before appending the route and logit buffers.

R272 took 767.413 s (128,098 tok/s), sampled RSS 113.0 MiB and MLX
peak 371.09 MiB. The 2,634,733-byte archive reproduced all weights and
validation probabilities bitwise. BPB 1.847213369, +0.008650 versus
R262 (95% 0.004835–0.012542), +0.014980 versus Gemma (0.010608–0.019267).
Only 12/45 blocks improved over R262. Gemma/CFN throughput was 1218/1392
uncached and 1303/1779 tiled, paired ratios 1.143 and 1.383, both 60/60.
CFN max TV 4.30e-6 with no top-1 changes.

## R273 delayed decay

Hold R262's effective peak learning rate of 0.0032 from step 512
through 16,384 and compress the remaining cosine schedule linearly
to finish at the same rate on step 48,000. The sum of rates increases
by 40.31% and the sum of squared rates by 70.00%. These are schedule
statistics; Adam's actual updates also depend on gradient history.

R273 took 686.131 s (143,273 tok/s), sampled RSS 110.8 MiB, MLX
peak 413.84 MiB. The 2,634,436-byte archive restored weights and all
106,168,320 probabilities bitwise. BPB 1.839683970 was +0.001120
versus R262 (95% −0.002051 to +0.004395, 19/45 blocks improved)
and +0.007450 versus Gemma (+0.001989 to +0.012140). Only the first
16 positions improved over R262. Gemma/CFN tok/s were 1217/1670
uncached and 1307/2193 tiled; paired ratios 1.369 (1.357–1.378)
and 1.679 (1.661–1.692), each 60/60. CFN max TV 7.01e-6, no flips.

## R274 tail averaging

Use R262's original schedule. After every 16th update from 45,968
through 48,000, incorporate the FP32 parameters into an online arithmetic
mean. The mean never feeds back to Adam. Export only this final estimator
at 48,000; generation uses one model. The mean sample age is 1,016 steps.
With independent equal-variance noise the mean would divide variance
by 128, but neighboring samples are correlated and drift can introduce
bias. Check the index sequence, flattening round trip and online update
against a separate FP64 synthetic mean before training. The training
loss printed at 48,000 precedes the last Adam update and averaging.
