# CFN R130–131: measuring the cost of sharing

## Context diagnostic

On the frozen R104 and R115 language endpoints, `cfn130_context.py`
scores only the final token of each of 12,288 training windows (one
batch every 125 updates). The input is the last 7, 16, 32 or all 64
shifted inputs. The full input includes BOS; shorter inputs reset both
field and posterior without prepending BOS. This changes boundary
conditions as well as the available history.

| Inputs | R104 bits/target | R115 bits/target | Gap |
|---:|---:|---:|---:|
| 7 | 4.766888 | 5.223564 | 0.456675 |
| 16 | 4.704353 | 5.203659 | 0.499306 |
| 32 | 4.681056 | 5.200999 | 0.519943 |
| 64 | 4.681825 | 5.210878 | 0.529053 |

The first gap is already 86% of the last. These are in-sample diagnostic
losses. They cannot separate local and field contributions.

## R130: change the gate/value pairing

For normalized input x, the Hessian trace at zero of SiLU(x·a)(x·b)
is a·b. Each group applies a common signed permutation and scales both
columns by 1/√8. Thus the original trace aⱼ·bⱼ/8 repeats across groups.
Pair gate j in group c with value (j+c) mod 48. The 384 traces are now
linearly independent as polynomials in the underlying entries because
each has unique monomials. This does not imply independent trainable
columns or predict a specific loss. Keep all four widths, the Adam
schedule, seed 107 and 48,000 ordered ClimbMix batches unchanged.

## R131: independent-coordinate reference

The R122 expanded representation has 686,800 + 1024×40 − 2×96×56
= 717,008 entries. The extra decoder and shorter output projections
implement a reassociation of the same factor products. For the control,
copy every expanded array once at **random initialization**, then apply
Adam to all coordinates independently for the entire R122 schedule.
The compact and independent models start at identical functions; Adam
steps in their two parameterizations need not have equal function-space
size. No trained checkpoint initializes another model.

Use BPE1024, 98,304,000 ordered training targets, final reload and paired
45-block development comparison. Provisionally define near-equivalence
as at most 1% excess BPB vs R131, reporting the bootstrap upper bound
as well as the point estimate. Require the compact model to beat R104
separately. FP32 payloads are 488,576 and 2,868,032 bytes. This ratio
does not account for runtime expansion or activation storage.

## Results

R130 took 624.70 training seconds and 408.8 MiB sampled worker RSS.
Reload BPB 2.103320370 was worse than R115 by 0.007552 (paired 95%
interval [0.002652, 0.012402]); only 12/45 blocks improved. The trace
identities held in all four layers. Reject this pairing for quality.

R131 took 563.53 training seconds with 406.4 MiB sampled worker RSS.
`cfn131_audit.py` resampled the same 45 contiguous blocks 10,000 times
for each ratio of summed bits. The common byte denominator cancels.

| Model | FP32 count | Reload BPB | Excess vs R131 (95% interval) |
|---|---:|---:|---:|
| R131 | 717008 | 1.910489419 | reference |
| R122 | 122144 | 2.097000231 | 9.762% [9.246%, 10.292%] |
| R115 | 122144 | 2.095768672 | 9.698% [9.161%, 10.233%] |
| R104full | 539344 | 1.901404381 | −0.476% [−0.688%, −0.274%] |

R122 and R115 each lost every block to R131. Their NPZ files are
494,346 bytes each vs 2,873,514 bytes for R131. The 1% criterion gives
1.929594 BPB; R104 remains the stricter target. This measures the joint
cost of tying and optimization in different coordinates, with one seed
and a reused validation set. R131 retains the 40-dimensional decoder
and is not an upper bound on what a 717K CFN can learn.

Fresh guarded checks passed for training and frozen audits, including
causal cuts, scan gradients, data replay and endpoint reload. First 512
held-out positions: FP64 max TV 2.3511e−6 for R131 and 3.5305e−6
for R130, zero argmax changes. All models scored zero unrestricted
R87 hits. Endpoint SHA-256:

```
R130 ea869a7f4b6a506ca3e51358421f87000dd942a468943d113892311f908b64cb
R131 14d0f25b0a6d6a14ea439346559418d143047177ed96a2b5c0f0c575a0ace3b4
```

## R132-F: spend the same FFN budget on independent SiLU units

Four layers × 72 units × (96 inputs + 96 outputs) = 55,296 parameters,
exactly the R115 FFN budget. All other initial tensors were checked
bitwise against R115. Each layer uses SiLU(norm(h) A) B; the original
384 shared SwiGLU units per layer are removed. This changes activation,
width and sharing together. The predeclared acceptance rule required the
paired upper bound vs R115 to be negative.

48,000 updates took 390.024 training seconds, 406.3 MiB peak sampled RSS,
494,290 bytes in NPZ. Reload BPB 2.146559113; R115 delta +0.050790440
[0.045462, 0.056430], 0/45 improved. Excess vs R131 12.357%
[11.686%, 13.039%]. Reject this change. Guarded training and separate
frozen audit passed. First 512 positions FP64 max TV 3.075e-6 with
zero argmax changes, R87 unrestricted 0/2048, four-choice 496/2048.
SHA-256 `4bc439c414235ca9e81188c2c2a0c8835ae3601247b4d07e20833e39b1273679`.

## R133 and R134: allocate rank by input frequency

Replace the tied 40-dimensional factorization in R115 with 224 independent
96-dimensional rows and 800 rows sharing a rank-26 subspace. This preserves
the embedding budget: 224×96 + (800+96)×26 = 44,800. Store the partition as
128 bytes in `head.bits` alongside `exits.npz`. The decoder still computes
all 1,024 logits for both branches. Each model has 122,144 FP32 parameters.

R133 takes the 224 most frequent shifted inputs (including BOS) in the
first 512 training batches, covering 70.4113% of those positions. R134
assigns the same number of rows using a seed-107 random permutation.
Both use the same raw initialization draws, with different row assignments.
The frozen audit reconstructs the partition from the pinned training cache,
verifies exact bit agreement, and independently fills the full FP64 table.
R133 training took 608.686 seconds, with 415.9 MiB sampled worker RSS and
494,668 bytes for the checkpoint plus partition.

R134 covered 17.6937%, took 608.479 seconds and peaked at 415.8 MiB.
Both guarded training jobs and the separate frozen audit passed.

| Reload | BPB | excess over R131 (95% paired) | FP64 max TV, first 512 |
|---|---:|---:|---:|
| R133 | 2.089034428 | 9.346% [8.816%, 9.872%] | 3.179e-6 |
| R134 | 2.123977451 | 11.175% [10.699%, 11.659%] | 3.527e-6 |

R133 minus R134: −0.034943 [−0.040539, −0.029400], 44/45 blocks improved.
R133 minus R115: −0.006734 [−0.011423, −0.001916], 31/45 improved.
R133 minus R104: +0.187630 [0.178430, 0.197615], 0/45 improved.
The paired bootstrap captures block variability on a reused validation set;
it excludes seed and model selection uncertainty. Neither arm changed an
argmax in the FP64 sample. R87 unrestricted hits were zero for both;
four-choice hits were 508 and 521 out of 2048, zero strict groups.

Checkpoint SHA-256:

- R133 `fbdd432412ea5a3ebbd4381f03c0991dae4a5feaf4e43607404092ea3c8a7306`
- R134 `298ec30ba4adbd39e9893e830a7e72af0944d19aabbd92bcbb8afdcce6a85455`

## R135: Adam before Walsh projection

The guarded `r133freq` diagnostic on 131,072 training targets partitions
the total BPB difference by target frequency after prediction. Relative
to R115, R133 gains 0.010666 BPB on frequent targets and loses 0.000798
on the rest. Relative to R104 it loses 0.110651 and 0.069885 BPB
respectively. These are additive contributions, each divided by the
entire sample byte count. They motivate keeping the R133 embedding and
testing the optimizer on the shared backbone.

For each of 20 Walsh matrices write `W = L a` in vector coordinates.
Each column of L has eight signed entries of magnitude `1/sqrt(8)`;
their supports are disjoint. Thus `LᵀL = I` including row and column
permutations. For a dense Adam direction d the least squares solution
to `min_b ||L b - d||²` is `b = Lᵀ d`. R133 runs Adam on `Lᵀ g`;
R135 runs Adam on g then projects its direction. These operations
generally differ. The remaining parameters keep ordinary Adam.

Both moments together grow from 977,152 to 4,976,896 bytes during
training. They are excluded from inference. The guarded precheck verifies
isometry, the original update on a synthetic batch, moment values and
orthogonality of the residual. Use the existing R133 endpoint as control,
without another independent seed. Require the upper bound of the paired
95% interval for R135 minus R133 to be below zero to adopt.

R135 took 598.415 s (422.1 MiB sampled RSS). Reload: 2.093280295,
delta +0.004246 [−0.000632, +0.009060], 18/45 blocks improved.
Keep the original optimizer. SHA-256 `f4ad1957288eabcc0e7dbab2814267e20128c12941a383724be5cb9b4fbf379f`.

## R136: three frequency tiers

Use the same training input prefix as R133. Allocate 128 direct rows,
424 rank-48 rows and 472 rank-16 rows sharing the first 16 projection
axes, with sqrt(3) gain for equal initial variance. This costs
128×96 + 424×48 + 472×16 + 48×96 = 44,800 learned scalars.
Input shares were 57.00%, 34.60%, 8.41%. At step 48,000: 598.766 s,
416.3 MiB sampled RSS, 494,736 checkpoint bytes plus 256 mask bytes.
SHA-256 `c597fc0c0186a9c749c7f3ee5bcd704a260acaabb73e45456f374ff150600d3b`.

Reload: 2.088549224, delta to R133 −0.000485 [−0.005677, +0.004825],
27/45 improved. Same adoption rule: retain R133. Excess over R131
9.320% [8.791%, 9.839%]; gap to R104 +0.187145. All 45 blocks lost
to both. R87 unrestricted 0/2048, four-choice 535/2048, zero strict.
FP64 max TV 3.46e−6 on 512 positions with no top-1 changes.
Separate guarded training and reload checks passed for each run;
the paired intervals cover development blocks, not seed variation.

## R137: local projection diagnostic

Take every 125th training batch, assigning them cyclically to A, B and C
(128 each). The token cache has no document boundaries; uncertainty is
by batch and may miss correlations across windows from one document.
On frozen R133 use the mean A gradient G for the 20 expanded Walsh maps,
holding all other parameters fixed. P = LLᵀ retains 12.888% of gradient
energy. Test −PG and −(I−P)G at the same Frobenius distances on B, with
0, 0.01%, 0.1% and 1% of the expanded maps' norm. Both select 0.01%.

On C, original BPB 2.07114711. In-space gain 0.000496 [0.000398,
0.000592], orthogonal gain 0.000517 [0.000257, 0.000770]. Difference
0.000021 [−0.000152, 0.000190] by 10,000 paired bootstrap draws. Neither
clears the 0.001 effect threshold. This local experiment cannot isolate
the dominant cause of the gap. No weights saved, no validation or
leaderboard score. Guarded isometry, orthogonality, displacement,
causality, and CE checks passed.

## R138: Walsh signs on SwiGLU values

Keep the four parameter sets independent. For a hidden unit
SiLU(aᵀx)(bᵀx) the Hessian trace at zero is aᵀb. In R133, shifting the
output group permutes the input groups and multiplies both factors by
the same signs. Hence each unit's trace repeats eight times. R138 adds
H[i mod 8,c] only to the value factor as a multiplicative sign, where
i is the coordinate within a 12-wide input group and c is the output
group. The first eight coordinates form a full-rank Walsh matrix, giving
eight independent trace polynomials per unit. Absolute values and the
isometry are preserved. This changes the functions available at the
same parameter count. It does not guarantee improved language quality.
Adoption requires BPB ≤2.070271 and paired upper bound below R133.

R138 replay `733d1c2d1eb103b80c52828c48c6e96e4c39e542e6646e4d2f6c31efa69bfffd`.
48,000 updates, 596.695 training seconds, 415.8 MiB sampled worker RSS,
494,668 bytes including the partition. Reload BPB 2.085169534. Relative
excess over R131 9.143% [8.648%,9.609%]. R138 minus R104 +0.183765
[0.175799,0.192264], zero blocks improved. Against R133 −0.003865
[−0.009000,+0.001067], 26/45 improved. Lowest compact point estimate;
both adoption criteria missed. Keep R133 as control. Independent guarded
training and audit passed, including unchanged gate, value magnitude,
trace rank and FP64 comparison (512 positions, max TV 3.395e−6, no
argmax changes). R87 unrestricted 0/2048, four-choice 533, strict 0.

## R139: independent sparse SwiGLU

Keep R133's embedding, routing and field maps. Each of four layers
has 384 units, each with 12 independent gate inputs, 12 independent
value inputs and 12 output links. Thus 66,848 + 4×384×36 = 122,144
FP32 weights. For each layer and group of 96 units draw three separate
permutations from PCG64(139). Unit j connects to the permuted indices
(j+k) mod 96 for k=0,…,11. Each coordinate occurs 48 times per map.
The coefficients retain their original initialization scale without
the Walsh replication divisor. MLX scatters into dense GEMM operands;
the parameter reduction does not imply sparse execution.

At the all-ones normalized input, retain only the first group's k=0
edges and set them to one. Up to permutations the FFN Jacobian is
SiLU(1) I + SiLU′(1) P for a permutation P. Unequal coefficient
magnitudes give invertibility. The determinant is analytic and nonzero
somewhere, so independent continuous Gaussian initialization yields full
rank almost surely there. This statement concerns the FFN after input
normalization, at one point. It gives no loss guarantee.

Use the original 48k replay, seed 107 and R133 optimizer. Require final
reloaded BPB ≤2.070271 and a negative upper paired 95% bound vs R133.
Check all twelve maps against independent row-wise permutation replay,
verify regular degrees and scatter adjoints, then run the shared causal,
FP64, phase, gradient and data checks.

R139 SHA `1af3044052b2b44f917d35728482855d48d4c16e3d701395957bb753948d355c`.
587.854 seconds, 420.4 MiB sampled worker RSS, 494,668 bytes including
partition. Reload BPB 2.090282362, +0.001248 vs R133 [−0.003519,0.006014],
21/45 improved. Excess 9.411% [8.878%,9.887%] vs R131. Reject. Both
guarded runs passed. FP64 max TV 1.876e−6, zero flips on 512 positions;
R87 unrestricted 0, choice 522/2048, strict 0.

## R140–141: write-dependent vs fixed retention

Return to R133. R140 uses a per-channel retention r=exp(−k⁴/2)
applied before writing, with k the sigmoid write gate. R141 fixes
r=exp(−1/32), the same retention at k=0.5. With D(t,j) the product of
retentions after j through t, each normalized channel has coefficients

    D(t,j) k_j cos(φ_t−θ_j) / sqrt(1 + Σ_i D(t,i)² k_i²).

Their squared norm is below one by cos²≤1. For writes j<l the relative
amplitude acquires the factor D(l,j), trading distant history for reduced
interference. The gate can change this ratio in R140.

Let c be cumulative negative log retention minus a channel-independent
constant (16 for R140, 1 for R141). Use keys k exp(c) and divide queries
by sqrt(exp(2c) + cumsum(k² exp(2c))). Multiplying numerator and
denominator by exp(−c_t) gives the expression above. Centering bounds
|c| by 16 at length 64. The extra expanded scalar marks the architecture;
no new learned parameter. The FP64 oracle instead rotates a complex
state and decays it by r, decays energy by r² and adds the current
write. Test both against R133 and each other, retaining the same final
checkpoint rule. Require R140 ≤2.070271 and paired 95% upper bounds
below zero against both R133 and R141.

Both trainings and the combined frozen audit passed fresh guarded checks.
R140: 612.61 s, 419.1 MiB sampled RSS, reloaded **2.078470094**.
R141: 613.77 s, 416.1 MiB, **2.086814430**. Against R133, paired
differences were −0.010564 [−0.015804, −0.005940] and −0.002220
[−0.006706, +0.002117]. R140 won 30/45 blocks against R141,
−0.008344 [−0.013834, −0.003192]. Mean decay rates may differ;
this does not isolate timing. R140 missed the absolute threshold.
It lost every block against R104 and R131, with 8.793% excess over
R131 [8.292%, 9.301%]. These are reused development windows,
one seed. FP64 max TV over the first 512 validation positions
was 2.880e−6 and 4.603e−6, zero flips. Both had zero unrestricted
R87 hits; four-choice 530 and 497 out of 2048, zero strict groups.

## R142: nonlinear tail scores

Use R140 as an exploratory control. For each branch add
`0.5 log cosh(q D E_iᵀ)` to each of the 800 tail logits, where
D alternates +1 and −1. Evaluate the extra projection for all 1024
tokens for regular matrix shapes, zero the correction for the 224
frequent rows, then normalize over the complete vocabulary. The
partition comes from training inputs alone. Extra compute is required.

Ignoring bias, the linear tail scores have rank at most 26 across
contexts. Restrict q to t times a vector with 27 nonzero, distinct
absolute signed projections. Derivatives of even orders 2 through
54 at zero give a Vandermonde matrix in squared projections, up
to nonzero row and column factors. This allows rank ≥27 on that
line; realized contexts and likelihood gains are empirical questions.
The FP64 check uses separate odd/even dot products and direct cosh.
Require final reloaded BPB ≤2.06076 and negative upper paired 95%
bounds against R140 for both total BPB and tail bits per **all**
validation bytes. Group by target only after prediction.

R142 trained in 779.30 s (423.3 MiB sampled RSS) and reloaded at
2.075673160, 8.646% above R131 [8.172%, 9.119%]. Against R140:
−0.002797 [−0.007371,+0.001880] overall and −0.001842
[−0.004406,+0.000770] from tail tokens. Both improved 28/45 blocks.
The point estimate is the lowest compact score so far, but misses
all three criteria and costs 27.2% more training time. Retain R140
for further experiments. R87 unrestricted zero, choice 548/2048,
strict zero. First 512 validation positions max TV 2.574e−6 vs
FP64, zero flips. Training and reload each passed fresh guarded checks.

## R143: isolate retention timing on frozen R140

For each layer and channel replace the instantaneous cost by its
mean over positions 2–64 on the original trajectories of the first
128 training batches (4096 windows). This minimizes squared log-rate
error and matches the geometric mean of survival over 63 transitions.
Layer means 0.26807, 0.25201, 0.22529 are far above 1/32. No fitting
or checkpoint selection. Recompute energy and field with each rate.

| Frozen intervention | BPB | Difference to next row, paired 95% |
|---|---:|---:|
| Uniform 1/32 | 2.112020 | +0.030417 [0.028905,0.031971] |
| Training channel means | 2.081603 | +0.003133 [0.002460,0.003807] |
| Original dynamic | 2.078470 | |

Both predeclared lower bounds are positive. Rate matching recovers
90.7% of the uniform intervention penalty along this path. The
remaining difference includes changes to later layers' trajectories.
The uniform intervention differs from R141, which trained under that
rate. The calibrated constants are diagnostic only. Fresh guard,
checkpoint and split verification, per-layer interventions, uniform
equivalence, prefix and scan checks passed. Logs `r142.log`,
`r142audit.log` and `r143.log` under `H22/r22`.

## R144–145: interacting before position mixing

Both start from the R140 architecture with fresh seed 107, 122,144
FP32 parameters, identical training order and schedule, and a fixed
48,000-step endpoint. R144 adds half the block's normalized input at
lags 0,2,4 to the first three 96-wide slices of the SwiGLU gate, and
lags 1,3,5 to the corresponding values. Missing history is zero.
R145 uses the normalized post-mix vector at the current position for
all six paths. Each of the four independently parameterized blocks
keeps its last 96 hidden units untouched. No R142 tail correction.

At the first block, consider the six normalized inputs as free
variables with the raw residual fixed. Group the even and odd lags
as x and y. A scalar output through F(Ax+By+c) has a mixed Hessian
of rank at most 96. With learned gate and value projections zeroed,
the new paths permit a diagonal mixed Hessian at zero with entries
d_i/8 for a linear readout with nonzero coefficients d_i on all 288
paired units. This is an existence result for the local operator.
The training test requires BPB below 1.9014 and negative upper
paired 95% bounds against both R104full and R145. The rolling check
replays six inputs at the FFN boundary only; the full model is
checked separately against a causal FP64 recurrence.

| Reload | BPB | Training s | Sampled RSS MiB | Max TV vs FP64, first 512 |
|---|---:|---:|---:|---:|
| R144 | 2.109638925 | 767.17 | 420.0 | 3.959e−6 |
| R145 | 2.076334009 | 687.75 | 419.9 | 2.480e−6 |
| R146 | 2.097057204 | 567.26 | 422.5 | 3.462e−6 |

R144 minus R145: +0.033305 [0.029239,0.037064], one of 45 blocks
improved. This contrast changes both time alignment and the source
before vs after mixing. R145 minus R140: −0.002136 [−0.007719,
0.003835]. Reject the proposed lag pairs.

## R146: exchange learned projections for independent frequent outputs

Starting from R140's design, replace the four learned down projections
with signed, permuted DCT-II blocks, four per layer, generated by PCG64
seed 146. Each stacked matrix B satisfies BᵀB=0.28²I. Use the freed
18,432 coordinates to untie the decoder rows for the 192 most frequent
shifted inputs in the first 512 training batches. Their initial values
copy the random input rows. The two masks occupy 256 bytes in addition
to the 493,928-byte NPZ. Runtime matrices still use memory.

R146 missed the 2.043057 target. Relative to R140 the overall gap was
+0.018587 [0.013661,0.023913]; the selected rows contributed +0.007300
[0.003661,0.010946] using the full byte denominator. Reject this trade;
the experiment cannot isolate the effect of untying alone.
Each of the three training jobs and both reload jobs passed fresh
guards. No FP64 argmax changes on the sampled positions or unrestricted
R87 hits on any of these models. See `r14{4,5,6}.log`, `r145audit.log`
and `r146audit.log` in `H22/r22`. Intervals on repeated development
windows quantify within-run variation, excluding seed variation.

## R147: training-only factorial diagnostic

`scripts/cfn147.py` independently releases four groups of R140 weights
at random initialization: FFN, lag, field projections and lexical
maps (including full untied decoder and both output maps). The final
group retains the shared bias factorization. Counts range from 122,144
to 773,920. Use the same first 47,488 ordered training batches and
unchanged schedule in all 16 arms. Compare frozen losses on the next
512 training batches. No validation, benchmark entry or saved weights.

Resample 64 blocks of eight batches 10,000 times. For the eight first
and last marginal gains use Bonferroni simultaneous 95% intervals.
Prioritize a group if both lower bounds exceed 0.085 bits per byte.
Explore mean marginal gains over all 24 orders and pair interactions
averaged across the four remaining settings. The comparison includes
Adam parameterization effects and unequal added coordinate counts.

All 16 arms passed initialization, causal and gradient checks under
the fresh guard (`H22/r22/r147.log`, sampled worker peak 439.8 MiB).
Releasing all four groups reduced suffix BPB by 0.217162
[0.213369, 0.220973]. Positive numbers below denote reductions.

| Group | First (simultaneous interval) | Last (simultaneous interval) | Shapley |
|---|---:|---:|---:|
| FFN | .147600 [.143524,.151583] | .089583 [.086605,.092553] | .115595 |
| Lag | .011824 [.009173,.014473] | .004008 [.001975,.005965] | .005152 |
| Field | .024033 [.021441,.026629] | .009586 [.007783,.011463] | .013903 |
| Lexical | .116494 [.113137,.120208] | .054118 [.051288,.057087] | .082513 |

Only FFN cleared both bounds. FFN and lexical gains overlap: mean
interaction −.050760 [−.052036,−.049438]. The lexical group actually
has a larger mean gain per added coordinate (.491 vs .299 BPB per
million, simple ratios). Neither ratio estimates the effect of moving
a few parameters. These are diagnostic training-stream contrasts only.

## R148: interleaved Walsh FFN

Keep R140's initialization, retention, optimizer and 122,144 parameters.
In each gate, value and transposed down projection, permute the 48
hidden columns of block (r,c) by j → (j+rc) mod 48 before any input
shuffle. This preserves the expansion's Frobenius isometry. To compare
two columns, align their shared coefficient indices d = ±(c−r) mod 8.
The signature at d is (j+c((c∓d) mod 8)) mod 48. Among seven adjacent
steps of d, at most two involve a wrap for either column. At any other
step, equal signatures imply equal slopes ±c modulo 48, hence equal c
and then equal j. All 384 column squared norms are distinct polynomials;
they can still coincide at particular weights. The guard enumerates both
directions and checks the adjoint, FP64 reconstruction and causal scan.

Accept only if the final reload reaches ≤2.043057 BPB and the paired
95% upper bound against R140 is negative. A separate optimizer proposal
to rescale Adam by gradient agreement is excluded from this contrast.

R148 missed both gates. Training took 608.01 s (419.1 MiB sampled
worker RSS). Fresh guarded reload scored 2.082239491, +0.003769
[−0.001220,+0.009460] vs R140, 24/45 blocks improved. First 512
positions: FP64 max TV 3.073e−6, zero argmax changes. R87 full
vocabulary 0/2048, four-choice 498/2048, both strict 0/512.

## R149: FFN gradient agreement

Restart seed 107 with the R140 architecture and unchanged 48,000-step
schedule. For each FFN coefficient, use the eight signed contributions
gᵢ to compute c=|Σgᵢ|/Σ|gᵢ| (zero at zero). Preserve Adam moments
of the summed gradient. Multiply its direction by (1+c)/2 elementwise
and restore the original Frobenius norm separately for each glu and
down tensor. A signed replication map W has one nonzero per row, so
the Jacobian of |Wθ| at θ=1 equals |W|. Use its transpose on absolute
dense gradients and check both pulls against explicitly indexed NumPy
blocks. The guarded preflight also checks moments, directions and
norms. Retain only if the final paired BPB interval vs R140 lies
entirely below zero. The checkpoint uses unmodified R140 inference.

R149 failed the gate: 2.082206028, +0.003736 [−0.000620,+0.008272]
vs R140, 20/45 improved. Training took 633.78 s (425.0 MiB sampled
RSS). Reload FP64 max TV 2.829e−6 over 512 positions, zero flips.
R87 unrestricted 0/2048, choice 508/2048, both strict zero.

## R150: halve FFN sharing and hidden width together

Change only R140's FFNs from eight groups of 12 input channels to
four of 24. Keep 48 gated units per group, the original input
shuffle and 13,824 coefficients per layer. Divide the up projection
initialization by √2 and preserve the down scale. The four-way
Walsh expansion uses ±1/2. The guard checks matched random draws,
the adjoint and independent FP64 block products. Sharing, hidden width
and relative Adam steps change together.

Training took 489.005 s (418.2 MiB sampled RSS), 20.2% less time
than R140 in these single runs. R150 reloaded at 2.078234967 BPB:

| Reference | Difference | Paired 95% interval | Blocks improved |
|---|---:|---:|---:|
| R140 | −.000235 | [−.005516,+.005321] | 24/45 |
| R142 | +.002562 | [−.002349,+.007622] | 21/45 |
| R131 | +.167746 | [+.159347,+.176191] | 0/45 |
| R104 | +.176831 | [+.168901,+.185458] | 0/45 |

The upper bound vs R140 exceeded zero, failing the quality criterion.
FP64 max TV 2.837e−6 over 512 positions, zero flips. R87 unrestricted
0/2048, choice 515/2048, both strict zero. Both trainings and both
audits passed separate guards. Logs: `H22/r22/r{149,150}{,audit}.log`.
The intervals reflect resampling reused validation blocks, excluding
seed and hardware variability.

## R151: decompose the R147 lexical gain

Use the R147 training-prefix and suffix protocol, starting from the
same expanded R140 random weights. Keep the bias factorization and
all nonlexical maps fixed in design. Check identical initialization,
gradient addition for tied tables, separate write paths, scan gradients
and causality before training. No validation data or checkpoint exports.

| Arm | Input | Decoder | Output maps | Parameters |
|---|---|---|---|---:|
| A | partitioned | tied | Walsh | 122144 |
| B | partitioned | independent partitioned | Walsh | 166944 |
| C | dense | independent partitioned | Walsh | 220448 |
| D | partitioned | independent dense | Walsh | 220448 |
| E | dense | independent dense | Walsh | 273952 |
| F | dense | independent dense | dense | 290080 |

Estimate AB (untying), BC and DE (input), BD and CE (decoder), EF
(output maps) as first minus second BPB. Require lower simultaneous
95% bounds above .029124 for priority, in both backgrounds for input
and decoder. Bonferroni over six comparisons; AF is a separate replay
check against R147. These interventions change capacity and optimization.
Unbinding all tokens cannot identify a frequency-specific effect.

`H22/r22/r151.log`: all six guarded arms completed (432.0 MiB sampled
worker RSS). Gains on the training suffix:

| Contrast | BPB reduction | Simultaneous interval |
|---|---:|---:|
| AB | .057554 | [.054893,.060298] |
| BC | .021666 | [.019292,.024303] |
| DE | .014549 | [.012544,.016460] |
| BD | .021447 | [.019155,.023774] |
| CE | .014330 | [.012242,.016393] |
| EF | .019975 | [.017792,.022292] |

Only AB passed. It adds 44,800 coordinates. AF was .113524
[.111064,.116097] (ordinary 95%), .002970 below R147's .116494.
The endpoint contrast did not reproduce exactly. The logs retain
contrasts only, so they cannot localize the discrepancy to A or F.

## R152: partial untying within budget

Keep R140, reduce the tail rank from 26 to 25 and rescale the retained
projection by √(26/25). Spend the freed 800+96 coordinates on a
zero-initialized 224×4 output correction for the frequent partition.
Its fixed basis is rows 1 through 4 of the orthonormal 96-point DCT-II,
excluding DC. Test isometry, rank, decoder isolation and an independent
FP64 cosine sum. Retain only if the 48,000-step reload's paired BPB
interval against R140 lies below zero. Report both partitions' loss
contributions with the full byte denominator. This tests the net trade.

R152 trained in 612.66 s (422.0 MiB sampled worker RSS). Final SHA-256
`99edad033ddedf8acf0f7437a67a8b452f2a674d2ba72f629e8241089f705f0c`.
Separate guarded reload: 2.079312084 BPB, +.000842 vs R140
[-.003871,+.005451], 20/45 blocks improved. Head +.002336
[-.001655,+.006264], tail −.001494 [−.003587,+.000572]. Reject this
allocation; these contrasts do not isolate either change. Relative excess
vs R131 8.837%; +.177908 BPB vs R104. FP64 max TV 2.667e-6 with no
argmax changes on the first 512 positions; R87 0 unrestricted, 495/2048
four-choice, no strict groups. Both guard runs passed (`r152{,audit}.log`).

## R153: opposite decoder rotations

Keep the R140 trainable tensors, training order and optimizer. For each
adjacent pair (a,b) in a decoder row, emit (63a−16sb,63b+16sa)/65,
where s is +1 for the frequent partition and −1 otherwise. The identity
63²+16²=65² preserves the two within-partition Gram matrices. Cross-partition
products may change. This introduces no independent decoder parameters.
Check against FP64 block matrices, unchanged inputs, per-row cosine 63/65,
and decoder intervention. Require the upper paired 95% bound against R140
below zero for retention at step 48,000; report both contributions.

R153: 613.49 s, 445.8 MiB sampled RSS, SHA-256
`d017d60e7f644b2e55c0ff6093f6d7cad5ca70ef5edb3bfda6512714571b1084`.
Reload 2.075632935 BPB, −.002837 vs R140 [−.007128,+.001668], 29/45
blocks improved. Head −.001069 [−.004695,+.002735], tail −.001768
[−.003898,+.000323]. Exploratory comparison with R142: −.000040
[−.004843,+.004675]. Lowest compact point estimate, fails retention.
Excess vs R131 8.644%; vs R104 +.174229 BPB, 0/45 blocks improved.

## R154: coordinate values and independent gates

Start from R140, replacing each FFN with F(x)=B(x ⊙ SiLU(Ax)) on the
normalized input, using column notation. A is dense 96×96; B has two
48×48 diagonal blocks. Each FFN keeps 13,824 parameters. For fixed
invertible B, x with nonzero coordinates, D=diag(x), and J the input
Jacobian, K=2B⁻¹dJ₀[H]=DH+diag(Hx). Thus H=D⁻¹(K−diag(D⁻¹Kx/2)).
Local controllability at one input does not establish joint control at
many inputs. Test this inverse away from zero, grouped products and
gradients against separate products, and independent FP64 inference.
Require ≤2.043057 BPB and a negative paired upper bound vs R140.

R154: SHA-256 `790c8046fd49053107497b96be9590c0b2b42447d510026a631cd143ca61e170`.
Reload 2.091206255 BPB, +.012736 vs R140 [.007470,.017891] and
+.012971 vs R150 [.007609,.017986], only 7/45 blocks improved against
R150. Train 462.72 vs 489.01 s (5.4% shorter), sampled RSS 419.2 vs
418.2 MiB. Reject. Times are single training runs excluding validation.

Both training runs and both independent reloads passed fresh guard checks
(`H22/r22/r153{,audit}.log`, `r154{,audit}.log`). FP64 max TV on the
first 512 positions 2.814e−6 and 2.577e−6 respectively, no flips.
R87 unrestricted 0/2048 for both; four-choice 520 and 505, no strict
groups. Intervals resample 45 validation blocks; they omit training seed
variation and repeated development-set selection.

## R155: unrestricted FFN output

Each layer uses four 24×24 gate and value blocks conjugated by the normalized
4-way Walsh transform, followed by a free 96×96 projection. This moves
capacity to the output while reducing hidden width from 384 to 96. For
generic hidden features of full row rank, this projection can interpolate
96 arbitrary output vectors. The first 96 positions of the last training
batch include two identical BOS contexts: all four matrices had rank 95.
Skipping the second BOS and taking one more position restored rank 96;
smallest/largest singular values were 0.000131, 0.000421, 0.000587,
0.000138. Exact interpolation can be poorly conditioned.

122,144 FP32 parameters, same seed and 48,000 updates. 424.61 s, 421.8 MiB
sampled worker RSS. Reload 2.089584097 BPB, +0.011114 vs R140 (paired
95% [0.006038, 0.016427], 12/45 improved), +9.374% vs R131. Reject.
Fresh guarded training and audit passed (`H22/r22/r155{,audit}.log`);
first 512 positions FP64 max TV 5.174e−6, zero flips; R87 unrestricted
0/2048, four-choice 507, no strict groups. Single seed, reused validation.

## R156: rotating the shared Walsh maps

Each gate, value and transposed down map uses 96 × 47 coefficients.
Complete each group with the sum of columns 1 and 2 divided by sqrt(2).
After Walsh expansion, rotate adjacent row pairs before the fixed shuffle.
Four pairs share one angle; the eight groups learn independent angles.
This costs 8 × 12 angles per map, exactly offset by removing one column.
For group matrix W and orthogonal R, (RW)ᵀ RW = WᵀW. Relative group
orientation can now change while the per-group Gram matrix stays fixed
at fixed coefficients. Zeroing trained angles tests dependence; it does
not estimate the effect of retraining with fixed angles.

Seed 107, 122,144 FP32, 48,000 steps, 625.86 s, 424.9 MiB sampled RSS.
Fresh guarded training and reload audit passed (`H22/r22/r156{,audit}.log`).
SHA-256 `b8b0d3998bf5793e3705d47b721d97258e014b191a379b525ecbd7739f596434`.
Reload 2.077702623 BPB; paired differences (45 blocks, 95% bootstrap):
R140 −0.000767 [−0.006189, +0.004823], R153 +0.002070 [−0.003058,
+0.007324], R104 +0.176298 [+0.167549, +0.185768]. Excess vs R131
8.752%. RMS angles 0.191, 0.220, 0.218, 0.264 radians. Resetting angles
gave 2.434342 (+0.356639 [0.343741, 0.369644]). Strong dependence,
no clear gain over R140. First 512 positions FP64 max TV 4.119e−6,
zero flips. R87 unrestricted 0/2048, four-choice 516, one choice-only
strict group. Reused validation, single seed. Retain R153 as best point.

## R157 and R158: interaction across two past positions

Keep R140's weights, initialization and training budget. In each of the
four independent layers let `z` be the SwiGLU output, `a=tanh(z[t-2])`,
`b=tanh(z[t-1])`. Before the down projection add `a*b/4` (R157) or
`(a+b)/8` (R158). Skip both corrections for the first two positions of
each 64-token window. The cache has no document markers. The local
branch now sees up to nine inputs. No additional fitted coefficients.

On a grid of two independently varied past features with rows Z, the
extra term for one output has matrix `Z diag(w) Zᵀ / 4`. Positive w
and full row rank Z suffice for full rank; signed weights may cancel.
The corresponding additive term has rank at most two. This argument
covers only the added path at fixed layer inputs. Contextual features
need not vary independently across positions.

Compare fixed reloaded endpoints. Require R157 to beat R104 and R158
with negative one-sided 97.5% upper bounds for both paired differences
(45 contiguous blocks, 10,000 resamples). Also report R140 for context.

Both guarded runs and the separate guarded `r158audit` passed. Fixed endpoints:

| Arm | Training s | Sampled RSS MiB | Reload BPB | FP64 max TV (512) | R87 unrestricted / choice |
|---|---:|---:|---:|---:|---:|
| R157 | 858.28 | 423.3 | 2.078161486 | 2.993e−6 | 0 / 473 |
| R158 | 840.36 | 421.4 | 2.082284628 | 2.909e−6 | 0 / 494 |

Zero FP64 argmax changes and zero strict R87 groups in either setting.
Removing the new branch left the first two predictions unchanged and affected
later ones. R157 minus R158 −0.004123 [−0.009010,+0.000266], 26/45 wins;
minus R140 −0.000309 [−0.004705,+0.004067], 24/45; minus R104
+0.176757 [+0.168987,+0.185104], 0/45. Reject on both primary bounds.
SHA-256 in order:
`90ce4438f856039b780ccdadd13d7bbac6f8c98c51785a73d5669359403c8cf5`,
`f506271d3fe77206f1ceff24d987fd556d9f9ae70242593ed2959da6b8fe68fd`.

## R159: reshape compact Adam directions

Use R140 inference, initialization and training schedule. For each of
12 compact 96×48 directions D (gate, value, transposed down per layer),
normalize by the Frobenius norm, compute `Y=3X−X(XᵀX)` and rescale Y
to the original norm. Zero stays zero. Keep Adam moments unchanged.
On [0,1] the singular value map `s(3−s²)` is increasing with decreasing
relative gain. Each ratio to the largest singular value is nondecreasing,
so stable rank cannot fall in exact arithmetic. This may amplify noise.
Check against FP64 SVD. Require the final reload to beat 1.901404381 BPB
and the 95% paired upper bound against R104 to be negative.

Guarded training and independent reload passed (`r159.log`, `r159audit.log`).
SHA-256 `9b681365ba8383ca818b634c736de77527a067285bd1aded9a934810be33b78a`.
586.85 s, sampled peak RSS 422.8 MiB. Reload BPB 2.082392947, excess
8.998% over R131. Paired differences vs R140 +0.003923 [0.000356,0.007455],
15/45 blocks improved; R153 +0.006760 [0.001610,0.011818], 13/45;
R104 +0.180989 [0.172747,0.189584], 0/45. First 512 positions FP64
max TV 5.360e−6, zero flips. R87 unrestricted 0/2048, choice 510,
both strict 0. Reject this optimizer change. Single seed, reused validation.

## R160–161: input byte endpoints

For each ordinary token add one quarter of the difference between the
embeddings of its first and last bytes to its input embedding. Leave the
decoder and special tokens unchanged. R160 uses the same pinned BPE1024
as R140; 745 rows change. R161 permutes the 256 single-byte references
with seed 161, preserving collisions. Reconstruct the two index vectors
from the tokenizer when loading. The expanded input and decoder tables
occupy separate buffers, with no extra trainable parameters.

For the added linear map N, single-byte rows have zero correction and
only those rows are read, hence N²=0. The inverse of I+N is I−N.
This preserves the rank of the input table but changes the relationship
to the decoder. Use the R140 schedule, seed 107 and final 48k endpoint.
Require negative one-sided 97.5% paired upper bounds vs R161 and R140,
plus a lower BPB than R104 for the overall goal.

Guarded training and frozen audit passed. R160: 609.62 s, 425.3 MiB,
2.078595853. R161: 603.93 s, 419.9 MiB, 2.069007539. R160 minus R161
+0.009588 [0.004866, 0.014768], minus R140 +0.000126 [−0.004989,
0.005256]. Reject the spelling hypothesis. The shuffled control sets
an exploratory low: −0.009463 [−0.014530, −0.004158] vs R140, 36/45
blocks won, but +8.297% vs R131 and +0.167603 vs R104 (0/45).
Max TV vs FP64 over 512 positions 5.41e−6 / 2.99e−6, zero flips;
R87 unrestricted 0/2048 for both. Single seed, reused development set.

## R162: paired late FFN step size

Train R140 once through step 40,000. Branch from the same weights,
moments and generator state. Keep the original schedule or double only
the eight glu/down update rates for steps 40,001–48,000. This costs
56,000 updates total. No model export or validation. Compare pre-update
loss over the last 4,096 training batches, divided by their byte count.
Bootstrap 64 consecutive blocks in pairs, 10,000 draws. For baseline
minus doubled, a positive lower 95% limit supports doubling; a nonpositive
upper limit rejects it. This tests late adaptation on one stream only.

Guarded run passed, including agreement of the moments at the fork.
Over 21,424,675 training bytes the rates gave 2.066367561 and 2.067419429
bits/byte. Savings −0.001052 [−0.001204, −0.000862], positive in 2/64
blocks. Reject late doubling. No validation scores or checkpoint.

## R163: independent byte permutation

Change only the permutation seed from 161 to 163. Keep initialization
seed 107 and the final 48k endpoint. Require the paired 95% upper limit
for R163 minus R140 below zero for replication with a second mapping.

Guarded training and reload passed. 608.39 s, 423.3 MiB, 2.073333219.
Against R140: −0.005137 [−0.010033,+0.000024], 29/45 improved.
Replication criterion missed. Against R161: +0.004326 [−0.000547,
+0.009282]; R104: +0.171929, no blocks won. R87 unrestricted zero.
First 512 positions FP64 max TV 3.5242e−6, zero flips.

## R164–165: shifted decoder bases

Keep R161 inputs. Split 800 tail rows into four equal groups (seed 164).
Restrict their decoder to the first 24 coefficients and matching basis
rows, shifting output columns right by 24 times the group index in R164
and zero in R165. Each full-column-rank coefficient block preserves the
row space of its shifted basis. The stack can reach rank 96, witnessed
by a basis [I,0]. Require rank 96 on reload and negative paired 95%
upper limits for both total and tail contributions vs R165 and R161.

Both guarded runs and the independent reload passed. R164 (613.81 s,
428.5 MiB) reached rank 96 and 2.077860266; R165 (609.28 s, 423.0 MiB)
rank 24 and 2.071820486. Shift cost +0.006040 [0.001452,0.010624],
including +0.004920 [0.002457,0.007409] from tail targets. Reject.
Both lost all 45 blocks to R104 and had zero unrestricted R87 hits.
First 512 FP64 max TV 4.25e-6 and 2.39e-6, zero flips.

## R166: paired input rotations

Rotate 507 disjoint pairs of ordinary rows (seed 166) on input only.
With c=1−745/(16×1014), ||Q−I||²_F=745/8 matches R161's operator
perturbation. The feature Gram is invariant; realized embedding changes
can differ. Require a negative paired upper bound vs R161 at 48k.

## R167 proposal: Falcon temporal alignment

[Fast Weight Attention for Continual Learning](https://arxiv.org/pdf/2608.27763),
sections 4–5. Keep R161 and test the write pair alone. In real phase
coordinates b_t = [k_t cos(theta_t), k_t sin(theta_t)], D_t contains
the current per-channel retention repeated for both components.

    S_t = D_t S_(t-1) + b_(t-1) v_tᵀ
    e_t = D_t² e_(t-1) + k_(t-1)²  (one energy per complex pair)

Use b_−1=k_−1=0, e_−1=0; the read keeps its unit energy floor.
Shift before exponential rescaling; shifting the scaled key changes
the kernel by an extra retention factor. No future values. Same GEMM
contraction and 32×96 state per layer plus one delayed key. Compare
against an independent FP64 recurrence and intervene on suffixes.
This isolates alignment, omitting Falcon-1A's normalized gain. For a
later residual rule, scalar ridge shrinkage and diagonal CFN decay
have different stability conditions; rederive the bound before use.

R166 input rotation: 612.33 s, 426.5 MiB sampled worker RSS, reload
2.079364351 (+.010357 against R161, 95% [.005775,.015433]).
R167 delayed key: 635.66 s, 423.4 MiB, reload 2.077340452
(+.008333 [.003593,.013086], 15/45 blocks improved; +.175936
against R104, 0/45). SHA256 `4e33498a26c4fb006042538a0ccb58c43cc7394b6983f4b1fae9032b2f602146`.
Both used 122144 parameters, 48000 updates and separate guarded
training and reload checks. R167 first stopped before training on
a shadowed fixture variable; fixed and restarted with fresh checks.
First 512 FP64 max TV 2.565e-6 / 2.949e-6, zero flips, R87 unrestricted
0/2048 both. Reject both changes on the reused development set.

### MatMul-free LM: deployment hypothesis

[Zhu et al.](https://doi.org/10.1038/s43588-026-01089-4), public
abstract and figures 1–3, [preprint](https://arxiv.org/abs/2406.02528),
[GPU source](https://github.com/ridgerchu/matmulfreellm/blob/8222c153636c04bc322f1c99d927ff4499c40a06/mmfreelm/ops/fusedbitnet.py#L458-L477).
For ternary codes T and output scale s, y_j = s_j (sum of inputs
at positive codes minus sum at negative codes). Gate products,
normalization and rescaling remain. The public fused path invokes
F.linear; actual instruction savings depend on backend. Figure 3c
uses random weights at 1/3/7/14B. Loihi 2 throughput and energy
comparisons against edge GPUs do not predict Apple GPU performance.

R147 motivates independent ternary FFNs as a separate deployment
comparison. For four width-96 SwiGLUs with hidden size H and FP32
per-output scales, payload = 4×66848 + 4×3×96×H/4 + 4×4×(2H+96)
bytes. H=384 gives 391808 bytes before metadata vs 488576 for
122144 FP32 scalars. This buys 442368 independent codes but requires
separate accounting for latent training weights, partition, scales,
packing and runtime buffers. No measured BPB or latency yet. Keep
the equal-parameter track separate. A packed Metal implementation
should first reproduce an explicit signed-sum reference, then compare
batch-one generation with unpacked GEMV including scale and unpack
costs. CFN phase contractions and vocabulary projections remain.
