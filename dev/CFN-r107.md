# CFN R107: 122,144 independent scalars

## R121–123: remote sensitivity and read geometry

Use R120's schedule, seed, data order, 96 channels and 48,000 steps.
Only `read1..3` change: block index `d=r XOR c`, scaled by 1/sqrt(8).
R121 uses the sign of e_d e_r in an octonion basis, R122 the Walsh
sign of (r,c). Independent Cayley-Dickson and Sylvester references
check the Metal maps. The maximum Hurwitz relation residual on scalar
slices is 0 and 2 respectively; the full block matrix has no such guarantee.

|run|reloaded BPB|delta vs LT, paired 95%|wins /45|training seconds|sampled RSS MiB|FP64 max TV, 512 positions|
|---|---:|---|---:|---:|---:|---:|
|121|2.097844613|−.003431 [−.010065,.003703]|24|551.054|410.1|3.4435e−6|
|122|2.097000231|−.004275 [−.010500,.002650]|33|532.767|410.0|3.0734e−6|

No argmax flips in those precision checks. Removing phase increased BPB
by .468833 and .487551. R87 full vocabulary: zero hits for both;
four-choice hits/groups 509/0 and 506/1. Single runs on reused validation.
Training and reload audits passed separate guards. SHA256:

    121 ef258bafaa6735a700ab2a045e3c4f9f6baddc94b9764b9434e75cbfb6f21c96
    122 f9c08279ffbe5b9711448846d216c8dadc6af32be82baab891cd0fb97b4dc408

R123 guarded diagnostic (`scripts/cfn123.py`): first 32 training windows,
eight shared orthonormal perturbations of input embeddings 1–47, BOS and
last 16 fixed. Central differences of 2 sqrt(p) at the last position give
rows D, categorical Fisher pullback F=DDᵀ. For W=F/tr(F), report medians
of trace, logdet(I+8W)/8, 1/tr(W²) at step .01. Halving .02 changed
each statistic by less than .5% in median relative terms. This measures
local sensitivity at a fixed absolute scale; it cannot quantify useful bits.

|run|trace ×10⁴|normalized logdet|participation|NNFT K1122 ×10⁸ [95%]|
|---|---:|---:|---:|---|
|120|1.215|.5443|3.090|6.448 [1.568,11.264]|
|121|1.339|.5325|2.852|−.992 [−2.512,.379]|
|122|1.267|.5308|2.790|−1.110 [−2.771,.406]|

Both XOR variants increased trace on 23/32 windows. Directional diversity
fell in median. NNFT uses the first two histories with a shared final 16,
log odds of IDs 65 vs 66, 1024 Gaussian draws per checkpoint at .002
tensor RMS, unbiased cumulant and 1000 bootstrap resamples. Intervals
are marginal, conditional on one pair and checkpoint, without multiplicity
correction. They do not test cross-model differences or establish reasoning.

Compare the reloaded step 48,000 endpoint to LT's 2.1012755931671285
BPB. The stretch goal is 1.92. Shard 0, BPE1024, 32 x 64, 98,304,000
targets, validation shard 6542 (103,680 targets / 262,007 bytes).
No graph training or additional language updates. Seed 107, Adam peak
0.005 (half the R93 schedule). The validation sets are reused for
development; no checkpoint selection within a run.

R107 keeps 96 channels. Eight groups each consume 12 input coordinates.
At layer i the input to lag, field projection and SwiGLU is permuted
i times by the 8 x 12 transpose shuffle. Residual coordinates stay fixed.
For a 12 x 12 map in each group the parameter count falls from 9216 to
1152. The rank of a block diagonal is the sum of its block ranks; an
invertible permutation preserves it. This does not give arbitrary dense
mixing. The tied embedding factorization limits each branch's pre-bias
logit matrix to rank 40.

| Weights | FP32 scalars |
|---|---:|
| Shared embedding and projection | 44,800 |
| Factored vocabulary bias | 5,200 |
| Four grouped SwiGLUs, 48 hidden per group | 55,296 |
| Lag projections | 4,608 |
| Three phase-field projections and readouts | 9,216 |
| Two output projections | 2,304 |
| Five diagonal lags, clocks and route | 720 |
| Total | 122,144 |

MLX materializes 686,800 entries including zeros and factor products.
Dense multiply costs apply. The FP64 NumPy check uses independent
grouped einsums, direct phase differences and probability-space Bayes
updates. Compare all 1024 probabilities on two synthetic length-64
sequences per snapshot. Check gradients against explicit prefix scans,
future-token interventions, replay and data hashes before training.
For paired evaluation use 45 contiguous blocks of 36 windows and
10,000 bootstrap draws, preserving the byte denominator. This interval
measures sampling variation on this corpus only. Also report R87 and
frozen phase removal separately.

## Results

Training and the separate frozen audit each passed the guarded suite
and dedicated checks. SHA256 `8db0cb79c5ae3c1f379e44d2d9f3ef440d3b3956e67d06358d006d2da296d8c0`.
618.15 training seconds, 406.7 MiB sampled peak RSS. R107 2.120023,
LT 2.101276, delta +0.018747 [0.012945,0.024676]. R107 wins 8/45
blocks. Removing phase increases BPB by 1.025980 [0.972526,1.084505];
this intervention also alters kernel magnitude and sign. On 512 held-out
positions the FP64 check has max TV 2.24413e-6 and zero argmax changes.
Both models have zero unrestricted R87 hits (four-choice: 536 and 494).

## R108 follow-up

Same initialization, 122,144 scalars, optimizer and final-step protocol.
Replace one shared temporal weighting with four independent signed
phase kernels of four frequencies each, acting on 24 values each.
Use an orthonormal 8-group Walsh-Hadamard transform before grouped
SwiGLUs so each group sees a mixture from all groups. Lift only the
decoder to `E + .15 (E² - m) / sqrt(m + 1e-6)` where `m` is the
column mean of E². For E=AB the quadratic terms use at most 820
distinct degree-two monomials on 40 input features. This permits a
96-dimensional decoder column space without adding independent weights.
The expanded dictionary has 785,104 elements. Changes are bundled;
frozen interventions only measure dependence at the trained endpoint.

For the first 32 training windows, measure each head's kernel energy
distribution over positions i ≤ t for t = 32…63 (zero-based).
With `p_i = s_i^(2d) / sum_j s_j^(2d)` report median `1/sum_i p_i²`
and mean mass at lag ≥16. Check the reconstructed FP64 kernel against
the learned FP32 read. Degree 1 is the actual kernel. Degree 3 only
reweights the recorded scores, with no changes to downstream states or
validation predictions. Neither statistic measures task relevance.

### R108 results

SHA256 `6f7c275a9abe2225194bd74c7bb5c763acabd9c4a00e55b943e3e8b7d390f031`.
656.66 training seconds, 411.6 MiB sampled peak RSS. Separate guarded
training and audit passed. Reloaded BPB 2.129292 vs LT 2.101276,
paired delta +0.028017 [0.022659,0.034157], 2/45 blocks improved.
R87 unrestricted 0/2048, four-choice 492/2048, zero strict groups.
FP64 max TV 2.305e-6 with zero argmax changes on 512 validation positions.
Phase removal costs 0.071535 BPB. Reverting the decoder alone costs
0.167126 BPB, despite a small change in spectral participation (12.30
to 12.90 for rank 40 to 96). This shows dependence after co-training;
it cannot isolate the effect of adding the lift during training.
Across 12 heads the median effective position counts range from 5.64
to 16.43. Cubing frozen scores lowers that range to 1.55–4.00.

## R109: negacyclic block matrices

Return to R107 and change only how the eight learned blocks in each
grouped map are assembled. Output group j receives input i through
`W[(j-i) mod 8] / sqrt(8)` with a sign flip when j < i. This connects
every pair of groups while preserving the squared Frobenius norm of
the original block diagonal map: each block appears eight times with
squared coefficient 1/8. The constraint couples different group pairs.
Layers remain untied. The FP64 oracle uses a sign-extended input and
eight shifted products, independently of dense weight assembly. Seed,
data order, optimizer, 122,144 FP32 weights and 48,000-step endpoint
are unchanged. No auxiliary data. Retain the original linear decoder
and single signed phase kernel per layer.

### R109 results

SHA256 `328d8a2933a81c99cb08fa23d8262d3c8053b46ba9fbc54a43ff3ba0f5f6037d`.
589.94 training seconds, sampled peak RSS 407.8 MiB. Training and
separate reloaded audit passed their integrity checks. R109 2.103137
vs LT 2.101276: +0.001861 [−0.003279,0.006843], 22/45 blocks improved.
The point estimate misses both 2.103 and LT. Phase removal increases
BPB by 0.177653 [0.160237,0.198877]. FP64 comparison on 512 positions:
max TV 4.022e-6, zero argmax changes. Unrestricted R87 zero for both;
four-choice R109 464 vs LT 494 out of 2048.

## R110: learning rate only

Train R109 from the same initialization on the same 48,000 batches.
Given the original base schedule η, replace 0.5η by 0.32η(0.3+70η).
Peak 0.0032, final 0.000118615. This changes warmup, peak and decay
together. Score the final reloaded weights only for acceptance.

### R110 results

SHA256 `885f0d207bcedecff046db4154557c29733ae3fb4f3c5c3f090f23c2606c022b`.
584.56 training seconds, 406.8 MiB sampled peak RSS. The training and
audit gates passed separately. Reloaded BPB 2.101906 vs LT 2.101276,
delta +0.000631 [−0.005626,0.007014], 21/45 blocks improved. Below
2.103 but still behind LT. Removing phase increases BPB by 0.597695.
FP64 max TV 2.613e-6, zero argmax changes over 512 positions. R87
507/2048 and 1/512 strict with four choices; unrestricted 0/2048 and
0/512 strict. The candidate-only success does not qualify.

## R111: isolate the decoder lift

Repeat R110 from scratch with only R108's quadratic decoder term
(coefficient 0.15). Keep R110's single phase kernel per layer,
negacyclic maps, learning rate, initialization and fixed 48,000-step
endpoint. 122,144 learned FP32 values, 785,104 expanded elements.

### R111 results

SHA256 `b3b9f7d7abeb057ad80dcafa90c06ece50d67feee6fc2d539dba2ad7983021d9`.
585.60 training seconds, 409.6 MiB sampled peak RSS. Separate guarded
training and audit passed. Reloaded BPB 2.107172, delta to LT +0.005896
[0.001631,0.010520], 18/45 blocks improved. R87 unrestricted 0/2048;
four-choice 511/2048, zero strict groups. FP64 max TV 2.419e-6,
zero argmax changes on 512 positions. Decoder rank 40→96, spectral
participation 12.386→12.939. Frozen removal costs 0.157260 BPB, yet
training with the lift costs 0.005265 BPB vs R110 on this seed.

## R112: isolate four phase heads

Repeat R110 with four separate 4-frequency kernels reading 24 values
each in every field layer. Keep the linear decoder, negacyclic maps,
initialization, 122,144 FP32 weights, schedule and final-step protocol.
Test whether separate history selection offsets reduced frequency
resolution per kernel.

### R112 results

SHA256 `7f928bbb92e2536213005563096bd2c8aad836b720ae7a2844ed214b78dd21e6`.
632.87 training seconds, 407.6 MiB sampled peak RSS. Independent training
and audit gates passed. Reloaded BPB 2.104065 vs LT 2.101276, delta
+0.002789 [−0.002769,0.008912], 22/45 blocks improved. Max FP64 TV
2.755e-6 and zero argmax changes over 512 positions. Removing phase
costs 0.288233 BPB. Unrestricted R87 0/2048, four-choice 506/2048,
zero strict groups. Four heads increased training time by 8.3% vs R110.

## R113: decoupled weight decay

Restore R110's single head. Keep the same initialization, training
stream, schedule and endpoint. Subtract `0.1 η W` from the Adam
update using the pre-update weight for all tensors of dimension two
or higher. Exclude the clock vectors. Check both moments against raw
gradients and the first parameter update against the AdamW equation.

### R113 results

SHA256 `0dff9378bdea47d4eb02efea0fc95f180779bff5f2d91e331ab3f98a09787ed3`.
586.85 training seconds, 409.4 MiB sampled peak RSS. Separate training
and audit gates passed. Reloaded BPB 2.12115945, paired difference from
LT +0.019884 [0.014252,0.025308], 7/45 blocks improved. FP64 maximum
TV 1.334e-6, zero argmax differences on 512 positions. Phase removal
cost 0.473468 BPB. R87 full vocabulary 0/2048, four-choice 500/2048,
no strict groups. This decay setting regressed by 0.019253 vs R110.

## R114: contextual low-rank vocabulary bias

Use R110 Adam and the same endpoint, stream, parameter shapes and seed.
Replace `onehot(x%16) G P` with `u G P`, using the RMS-normalized local
branch `h` before any phase layers. Set `u[j] = sum_i h[16*i+j]/sqrt(96)`
for i=0..5. Under isotropic second moments this gives E||u||²=1.
The rank bound stays five, but histories ending in the same input can
now give different biases. Both experts share the result. Compare the
FP32 factorized product with a separate FP64 sum and precombined `G P`;
check zeroing G changes predictions on the synthetic fixture. Training
prechecks passed, including gradients, prefix causality and replay.

### R114 results

SHA256 `8bd3dc121ee1db5008a723f2d58040a6699e44cea9f86953c435588ec8fed822`.
591.43 training seconds, sampled peak RSS 410.1 MiB. Both integrity
gates passed. Reloaded BPB 2.102117724, delta vs LT +0.000842
[−0.003656,0.005472], 25/45 blocks improved. The aggregate still
trails R110 by 0.000211. FP64 max TV 2.9013e-6 and zero flips over
512 positions. Removing phase costs 0.578839 BPB. Unrestricted R87
0/2048, four-choice 529/2048, both zero strict groups.

## R115: Walsh signs on cyclic parameter sharing

Restore R110's bias and replace the wrap sign of block (i,j) by
`(-1)^popcount(i & j)`. Keep block index `(j-i) mod 8`, normalization
`1/sqrt(8)`, and the same initialization, optimizer and stream. Each
coefficient still occurs eight times, preserving squared Frobenius norm
under expansion. The sign pattern breaks the original negacyclic symmetry
within individual maps. Orthogonality of the sign rows alone does not
imply orthogonality of a learned map. Check norms and compare against
FP64 input rolls with independently constructed Sylvester signs.

### R115 endpoint and independent reload

`exits.npz` SHA256 `a9d61e3e55c53bc4dcc1fc029829c27cfc49ae18948d73ae3bde1b230ec311dc`.
Both guarded jobs passed, including separate weights-only gates, pinned
sources, causal interventions, gradients and training replay. Same 48,000
updates and 98,304,000 language targets; no graph updates or quantization.

| Model | FP32 parameters | Training seconds | Sampled peak RSS (MiB) | Reloaded BPB |
|---|---:|---:|---:|---:|
| R96 LT | 122775 | 538.005 | 513.4 | 2.101275581 |
| R115 CFN | 122144 | 583.990 | 406.1 | 2.095768672 |

R115 gains 0.006138 BPB over R110. Against LT the paired difference is
−0.005506908 on 262,007 bytes, with 28/45 adjacent blocks improved.
10,000 paired block bootstrap draws give 95% [−0.011274, +0.000501].
The point estimate wins on this reused development split. The interval
includes zero and omits seed and architecture selection uncertainty.
The 1.92 stretch goal remains 0.175769 BPB away.

On the first 512 validation positions the independent FP64 calculation
gives maximum TV 3.1523e−6 with zero argmax changes. Setting phases and
offsets to zero gives 2.660445218 BPB (+0.564677); this also changes
kernel scale and sign. Unrestricted R87: both 0/2048. Four-choice:
514 vs 494 hits, both zero strict groups. Local evidence:
`H22/r22/r115.log`, `r115audit.log` and `r96lt.log`.

### R115 incremental MLX decode

Freeze and expand the original FP32 checkpoint once. Each layer stores
`S_t = exp(-i dt_t) S_{t-1} + k_t v_t` with `dt_t` the learned angular
increment. Reading the real projection at the learned offset recovers
the signed relative-phase kernel without growing absolute angles. Carry
the lag features, cumulative key power and the posterior log odds for
each possible next observation. Only the observed input indexes these
odds. Reset on each independent 64-token window. State payload per row
is `(6*96 + 1024 + 3*(96 + 16 + 2*16*96))*4 = 44,608` bytes, excluding
weights, temporaries and allocator overhead.

`scripts/cfn115_decode.py` on MLX GPU, batch one, warm compiled greedy
decode, host sync per token. Same first prompt from `cfn_quality.py`,
three warmups, 60 alternating samples per path, time tokens 2–24.
Dense recomputes a padded window of 64; cached consumes one input.
Throughput p10/median/p90: 688/748/875 vs 1350/1472/1709 tok/s.
This excludes prefill and first token. No training speed claim.

Guarded `r115decode` passed prefix and weight interventions. On 103,680
validation positions, dense vs cached max TV 5.233e−6, zero argmax
changes, BPB delta −3.391e−8 (roundoff). All seven greedy continuations
matched for 24 tokens. On the first 512 positions only, dense vs cached
mean TV to the FP64 oracle was 6.593e−7 vs 5.780e−7; maximum 3.152e−6
vs 2.402e−6. Longer contexts remain unverified.

## R117: training cost and vocabulary rank

R116 remains a proposal. R117 uses R115's Walsh maps and Adam schedule.
Reduce per-group FFN width 48→40 in all four blocks, freeing 9,216
parameters. Increase tied embedding rank 40→48 (8,960 parameters) and
learn 256 base-token biases. Keep 122,144 FP32 parameters and 96 hidden
channels. With E=AB, compute each head's logits as `(h (W Bᵀ)) Aᵀ`.
This halves the inner dimension of both large vocabulary products.
Reference predictions and gradients still use the fully assembled E.
Same training stream and 48,000-update endpoint. Compare against R115
on both training seconds and reloaded BPB. This combined experiment
cannot isolate the effect of rank from the FFN, bias or initialization.

### Separate Metal timing protocol

Each compact Walsh coefficient occurs in eight distinct output positions.
One Metal thread writes these eight destinations including row shuffles
and GLU or phase column permutations. Its reverse pass gathers eight
signed gradients without atomics. Check the maps, probabilities, causal
prefixes, loss and all gradients against MLX before timing. Use only the
first 64 training batches, restarting Adam for each arm each round.
Exclude one warmup per arm and alternate order over six paired rounds.
No validation score or persistent training state from these measurements.

## R117–120 results

Six paired rounds gave median update times 12.385→11.498 ms for R115
and 11.136→10.477 ms for R117. The Metal path won every pair. R118–120
use R115 shapes and initialization, Metal expansion and rank-40 output
reassociation. Only Adam scale changes among these three.

|Run|Peak LR|Training s|Sampled RSS MiB|Reloaded BPB|Delta vs LT, paired 95% interval|FP64 max TV|
|---|---:|---:|---:|---:|---|---:|
|117|.0032|541.36|408.8|2.103055088|+.001780 [−.003517,.007363]|3.737e−6|
|118|.0028|538.30|409.4|2.106820870|+.005545 [−.000600,.012481]|3.060e−6|
|119|.0038|535.89|409.1|2.097480662|−.003795 [−.009928,.002965]|5.140e−6|
|120|.0032|534.74|409.4|2.097929821|−.003346 [−.008933,.002529]|3.814e−6|

R120 matched R115's schedule, saving 49.25 training seconds but costing
0.002161 BPB. Reassociation and gradient reduction order can change the
FP32 training trajectory; this comparison cannot separate their effects.
Retain R115 for quality. R119 and R120 beat LT's recorded 538.005 s and
2.101276 point estimates. Single-run timings, reused development windows
and intervals crossing zero preclude a robust superiority claim.

Each training run, frozen audit and the timing job passed its own guard
and path-specific checks. No top-1 changes in the first 512 FP64 comparisons
per run. All four scored 0/2048 unrestricted R87. Logs in `H22/r22`:
`walshmetal.log`, `r{117,118,119,120}{,audit}.log`. Endpoint SHA-256:

```
117 09a5fa7a85e965338df9bcec5456d0a55902ce43ae0049f36d17b3ebfc6990f2
118 16159968f290306d9ab69e8b1be9954413dcc051d7bde7aac41e65c2e5a3a85e
119 69961cc1abe6b0c7ae723c0f9faa1f66f0698ad13304e1209b0cde08000f051c
120 32f70183b1f9967e8d97ea0b172cef9a39ac977f6abb30d3df02efd8a447a6c7
```
