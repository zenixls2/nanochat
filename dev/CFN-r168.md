# R168: scale symmetry of the compressed FFN

Keep R161's seed, input transformation, tokenizer, data order, phase
memory, switch and 122,144 learned FP32 scalars. Only change the four
SwiGLUs. For normalized input x, gate a, value b and down vector d,
each hidden unit contributes

    d SiLU(aᵀx) (bᵀx + β),     β = 1/8.

At β=0, scaling b by s and d by 1/s preserves the function. In the
Walsh expansion the eight copies for each of 48 indices share this
symmetry. At β=1/8 the exact change for index j is

    (1/s_j − 1) R_j(x),  R_j(x) = β Σ_g d_gj SiLU(a_gjᵀx).

The guarded fixture applies all 48 scale changes simultaneously,
checks the finite response against this formula and the zero-bias
invariance, and finds 48 independent stacked R columns for each layer
at initialization. Also check identical non-FFN weights and the FP64
reference, causal suffix interventions and scan gradients. This test
does not establish independence from all other Jacobian columns or
conditioning on natural inputs. It targets 48/13824 = 0.347% of
coordinates per layer. The alternative projection of Adam steps off
the symmetry directions preserves the first-order function update.

Use only the reloaded 48,000-step endpoint. Require a negative upper
bound for paired 95% BPB difference vs R161 across 45 blocks. This
is a single-seed comparison on a reused development set.

## Follow-up: measure what the tying loses in function space

For a frozen compact checkpoint, compare gradients with respect to
expanded FFN coefficients at the same weights and on identical training
examples. Let P be the Walsh expansion for one projection, including
permutation and 1/sqrt(8) scaling. PᵀP=I. For a matrix G of per-example
loss gradients, the lost Gram matrix

    GGᵀ − (GP)(GP)ᵀ = G(I − PPᵀ)Gᵀ

is positive semidefinite. Its trace alone is misleading: averaging over
eight random signs also retains 1/8 of the energy in expectation. Split
the training sample in two, compare mean-gradient inner products across
splits and report each layer and gate/value/down separately. Distinguish
coherent omitted directions from large sample-specific noise before
reassigning parameters.

## Outcomes and R170 allocation

R168: 655.85 s, sampled worker RSS 434.8 MiB, SHA256
`88259d287249d77db9e5b8d17ae5fcc06ac8ecee71b9d56032fc2f86b9fd39fc`.
Reloaded BPB 2.076720537 vs 2.069007539 (R161), paired difference
+.007713 [.003378,.012189], 14/45 blocks improved. First 512 FP64
max TV 4.346e-6, no argmax changes, unrestricted R87 0/2048.
Reject the offset. Fresh guarded training and separate audit passed.

R169 (`scripts/cfn169.py`) passed independent guarded checks. Frozen
R161; 640 distinct batches at stride 75 from training shard 0,
20 groups of interleaved pairs of 16 batches each. Take the mean
gradient in each half, decompose by P and compute cross-half dot
products. Divide the mean cross product by the mean of the two
squared norms for alignment. All down projections had 20/20 positive
outside dot products. The samples can share documents.

| Down | Mean cross inside | Outside | Alignment inside | Outside |
|---|---:|---:|---:|---:|
| 0 | .00012304 | .00076813 | .05629 | .05056 |
| 1 | .00002475 | .00019398 | .03917 | .04363 |
| 2 | .00001699 | .00013471 | .04351 | .04922 |
| 3 | .00004292 | .00029993 | .10860 | .10815 |

Outside has seven times as many dimensions. Its alignment is similar
to inside. The highest raw outside dot product is down0, the highest
normalized alignment down3. Test these two directly in R170. Starting
from R161 initialization, give each half of the output channels its
own 4608-entry down map in layers 0 and 3 with identical initial values.
Reduce hidden units in layers 1 and 2 from 384 to 256 and rescale down
initialization by sqrt(384/256). Net cost 0; hidden width of residual
stream remains 96. No R168 offset. Same adoption criterion as R168.
This tests the net tradeoff, with no separate attribution to either
the middle-layer reduction or the increased end-layer capacity.

R170 guarded training and independent reload passed. SHA256
`08c4f6308df6e1c9bd30fc1e738727134bce1bec0ad8444965e3061af22486cb`.
592.79 s, 427.4 MiB sampled RSS. BPB 2.075783053, paired gap vs
R161 +.006776 [.002859,.010836], 15/45 improved. Gap vs R104
+.174379, 0/45 improved. First 512 FP64 max TV 3.043e-6, zero
argmax changes. R87 unrestricted 0/2048. Reject this allocation.

## R171: curved down projections

Keep R161's four 384-unit FFNs with 13,824 independent FP32 coefficients
each. For each down coefficient let p be its signed unit Walsh expansion
and q the same expansion negated on the last 48 output columns. Half the
support lies in each half, so p and q are orthonormal. Replay initial
coefficient a from seed 107, set s=.28/sqrt(48) and t=(theta-a)/s.
Use the expansion

    (a+s asinh(t)) p + s t²/(1+sqrt(1+t²)) q.

Its derivative is (p+t q)/sqrt(1+t²). Disjoint supports give JᵀJ=I.
The initial function and derivative agree with R161. The tangent can
rotate while its dimension stays fixed. The 18,432 fixed initial values
require 72 KiB at runtime if retained, reproducible from the initializer.
Test the final checkpoint against R161 with a paired 45-block interval;
require its upper bound below zero for adoption.

Guarded training and frozen audit passed. SHA256
`d434e6a388abd9601de09a01defb89d7d1e2849bfc05e9207d5b50b7977bdc3a`.
616.63 s, 428.6 MiB sampled RSS. BPB 2.078385939; vs R161 +.0093784
[.004656,.014316], 14/45 improved. Vs R104 +.176982, 0/45 improved.
FP64 first 512 max TV 3.502e-6, zero flips. R87 unrestricted 0/2048,
four-choice 496/2048 with one complete group. Reject.

## R172: mutually unbiased bases, gradient diagnostic

On R169's 20 pairs of 16 training batches per half, freeze R161.
Pull each down gradient back by output group, comparing the original
Walsh coordinates to 8 different orthogonal bases on 8x8 tiles of the
reshaped 96x48 coefficients. Sum negative pairwise inner product magnitudes
within each layer and half. Bootstrap 20 whole pairs. Require an upper
95% bound below 1 on the aggregate conflict ratio before full training.
This measures local gradients only; a changed forward map can alter them.

Guarded diagnostic passed (640 batches, 1,310,720 targets). The maximum
absolute cross-group projection entry fell from 1/8 to 1/64, but the
aggregate conflict ratio was 1.030597 [0.972799,1.084086]. Only the
fourth layer's point estimate decreased. Skip full training. This does
not estimate the BPB of a retrained model.

## R173–174: exchange of trainable directions

Compare six ordered exchanges between gate, value and down to no exchange
on each layer. Take every eighth compact coefficient in C order in each
branch. Freeze 576 donor coefficients at their seeded values. Redirect
the corresponding trainable deviations to the recipient Walsh directions
with the second half of output groups negated. The original directions
and additions are orthogonal. Retained seed values cost 9 KiB total.
Each layer retains 384 hidden units and 13,824 trainable FP32 coefficients.

R173 uses the R169 pairs of gradients a,b at frozen R161. For a removed
unit direction u and an added q, the change in projected inner product is
`(a.q)(b.q) - (a.u)(b.u)`. Check this against explicit FP64 projectors
and the MLX expansion adjoint. Select on pairs 1–10, require a positive
mean total change on pairs 11–20. All batches come from the training
shard previously seen by R161. This diagnostic estimates local gradient
transfer, with no validation scores or updates.

Guarded R173 passed. Chosen in layer order: value to down, value to down,
down to gate, value to down. Confirmation means (×1e-6): 6.059, −0.463,
−0.428, 7.644; total 12.811, positive on 8/10 pairs. Keep even the two
negative middle layers to avoid reselecting on confirmation. R174 uses
this fixed assignment from seed 107 for 48,000 steps; require the paired
95% upper bound on final BPB minus R161 to be negative for adoption.

R174 guarded training and independent audit passed. SHA256
`dba2a0388f44b1322525b907acc61f91711ba15b7b6adb1577cc16d6ee2d3940`.
599.17 s, 426.8 MiB sampled RSS. Reloaded BPB 2.076286097; vs R161
+.007279 [.001976,.012904], 17/45 improved. Vs R104 +.174882, 0/45.
First 512 FP64 max TV 3.229e-6, zero flips. R87 unrestricted 0/2048,
four-choice 509/2048, both strict 0/512. Reject. Local transfer at a
frozen trained endpoint did not predict this from-scratch comparison.

## R175: conditional sharing in the first FFN

For an orthonormal expansion P with one column per eight coordinates,
the mean squared bilinear error of 8PPᵀ−I divided by that of I is 7
on independent isotropic probes (trace of the squared operator divided
by ambient dimension). Actual hidden activations need not be isotropic.

Keep R161 except for the first FFN. Use three signs of its normalized
input to select r. For each Walsh replica c, permute each consecutive
octet of gate and value channels by XOR with c·r in GF(8), modulus
x³+x+1. Applying the same permutation after SwiGLU gives the exact
result with one gather. The down projection stays fixed. For distinct
routes r,s, c·(r+s) takes all eight values once as c varies. This changes
which channels meet each down weight without adding trained coordinates.
The 8×384 integer lookup is generated, costing 12 KiB at runtime.
Check all route intersections and compare with a separate polynomial
implementation before SwiGLU. Check hard decisions on all validation
positions in FP64 with the expanded weights held fixed. Require the
paired BPB interval against R161 to lie below zero before testing a
frequency-matched control.

R175 final SHA `c91d63cc3e9cd511252ccb8ed692592abfa191cae8e33fbfc706c9629915ccd0`.
Training and reload passed separate guarded runs. 48,000 updates,
637.28 s, sampled peak RSS 427.2 MiB. Reloaded BPB 2.082660201;
vs R161 +.013653 [.008050,.019510], 11/45 improved; vs R104
+.181256 [.171328,.191626], 0/45 improved. Excess over R131 9.012%.
Route counts 14536, 12755, 14240, 12891, 12517, 9333, 16443, 10965;
zero route changes in 103680 positions at fixed expanded weights.
Independent FP64 output check on 512 positions: max TV 3.5721e-6,
zero argmax changes. R87 unrestricted 0/2048, choice 498/2048,
both strict 0/512. Reject; skip the frequency control. This tests only
the first-layer joint gate/value permutation with a fixed down map.

## R176–177: continuous gains with fixed channel assignments

Keep R161's 122,144 learned FP32 values and all four FFN layouts.
In the first FFN only, let x be the normalized causal input. Multiply
each consecutive pair of 48-channel hidden groups by cos θ ± sin θ.
R176 uses θ_k = (π/16)tanh x_k for k = 0,...,3. R177 fixes all four
angles to π/16. R161 is the zero-angle control. Gradients in R176
include the dependence on x; no learned routing weights are added.

Each down coefficient appears once in each group with magnitude factor
1/√8 and disjoint support from the other coefficients. The inner product
of its effective columns for x,y is the mean of cos(θ_k(x)−θ_k(y)):
the two cross terms cancel inside each pair. Thus fixed-input expansion
is isometric and the cross-input inner product is at least cos(π/8).
This concerns the linear map from coefficients to effective weights,
not the Jacobian of the entire FFN or the independence of its features.

Use seed 107 and the same 48,000 updates. Compare the final R176
checkpoint against both controls on the same 45 blocks using 10,000
paired resamples. Require both two-sided 97.5% intervals below zero
for adoption (Bonferroni within this experiment only). This comparison
does not account for seed variability or repeated development-set use.

Reloaded R176 2.075785709 (631.64 s, 428.4 MiB) and R177 2.070250401
(625.29 s, 420.7 MiB). R176 minus R177: +.005535 [.001315,.009645];
minus R161: +.006778 [.002017,.011661]. Reject adaptive gains. R177
minus R161: +.001243, ordinary 95% [−.003220,.005635]. Both had zero
unrestricted R87 hits and zero FP64 argmax changes on 512 positions.

## R178: local regression, first FFN down projection

Freeze R161 and R175. Reconstruct the original training stream, verifying
every sampled prefix byte against the cache. Hash stripped documents into
A/B, retain one aligned 64-token window per unique document. Both sets
were seen during original training. Predict negative whole-window summed
NLL gradients at the first FFN output from its post-routing activations.
Normalize by A target RMS norm. T uses 256 full-batch Adam steps from
zero with the original warmup; C solves the Walsh ridge problem; U solves
the unrestricted ridge problem. All are offline FP64 fits to FP32 features
and gradients. No fitted weights are deployed.

For output group c, concatenate signed inputs H[(c−d) mod 8] / sqrt(8)
in coefficient order d, with sign (−1)^popcount(((c−d) mod 8) & c).
Sum the eight design Gram matrices and cross-products per token. Walsh
expansion preserves Frobenius norm, so a single 384-order Cholesky solve
with 12 right sides suffices for C. Use 1% of mean Gram eigenvalue as
ridge; check both quadratic excess identities and the model gradient.

Unpenalized B squared-error differences divided by B target energy:

| A documents | checkpoint | T−C | C−U |
|---:|---|---:|---:|
|512|R161|.00092339|−.01090635|
|512|R175|.00053119|−.00857213|
|4096|R161|.00085790|−.00061865|
|4096|R175|.00025866|−.00040136|

Same 512 B documents, 10,000 paired resamples. R175−R161 C−U interval
changed from [.001605,.003052] to [−.000060,.000499] in the exploratory
larger fit. T−C decreased in both comparisons. No robust attribution of
the BPB regression. Intervals condition on A and the trained checkpoints.
The first streaming replay failed: 2048-row FP64 reductions changed R175
T−C by 1.76e−5. Restoring the original 32768-row reduction and scaling
order passed both original replay checks without widening tolerance.
The Adam proxy is numerically sensitive. Logs: r177audit.log, r178.log,
r178large.retry.log under H22/r22.

## R179: one shared step across output groups

For each of 32 paired training batches from 1024+1024 distinct documents,
reset R161 and take a negative gradient step from one of eight first FFN
down output groups, cycling the source. Step norm is 0.1% of compact down
norm. Evaluate the full step S and its source-only effect C on the second
batch. The control preserves the source columns exactly. No probe saved.
Stratify 10,000 bootstrap draws by source. Differences in nats/token:

| comparison | mean | 97.5% interval |
|---|---:|---:|
| C − base | −.000015169 | [−.000029315,−.000001775] |
| S − C | −.000009382 | [−.000024929,+.000005871] |
| S − base | −.000024552 | [−.000045221,−.000003869] |

The source benefit transferred. The collateral effect is unresolved;
only four batch pairs per source. These are training documents.

## R180: fourth harmonic in the first FFN

Keep the R161 weights and training *layout*, initialize afresh. Change
only the first hidden activation to `SiLU(a)b + (ab)^2/16`. On a great
circle of normalized inputs, the even part of ordinary bias-free SwiGLU
is `ab/2`, containing only harmonics 0 and 2. Linear readout preserves
this restriction even with untied weights. The alternating average over
eight equally spaced points therefore vanishes. With a=b=cos(theta)
the extra term gives 1/128; Cauchy-Schwarz bounds the original single
layer's MSE on that example below by 1/16384. This does not bound the
stacked network's loss. Test the harmonic, derivative, intervention and
FP64 reference. Require the upper paired 95% limit versus R161 below
zero after 48,000 updates, seed 107.

Reject. Separate guarded training and reload passed (`r180.log`,
`r180audit.log`). Training 643.37 s, sampled worker peak 429.0 MiB,
SHA-256 `f63195f81e30af82a2356dabf6ae74f34de0e7b4a306d3877bda408f533d801c`.
Reload 2.075136201 BPB, +.006129 [.001867,.010604] versus R161
(14/45 blocks improved), +.173732 versus R104 (0/45), 8.618% above
R131. First 512 positions FP64 max TV 3.3615e-6, no top-1 changes.
R87 unrestricted 0/2048; choice 542/2048, zero strict groups.
By position quartiles the R161 deltas are +.003379, +.006005,
+.006607, +.008507. The harmonic test cannot establish which features
are useful for language modeling or explain this trend.

## R181: orthogonal output gradients for each hidden vector

Use R161 with only `down0` changed. Group the 384 hidden units into
48 octonions and the 96 outputs into 12. For each output compute
`sum_j w_ij h_j / sqrt(8)` via a signed XOR Metal expansion. Right
multiplication by `h_j` scales norms by `||h_j||`; disjoint output
coefficients give `J J^T = ||h||² I_96 / 8` for the Jacobian with
respect to 4608 compact coefficients. This says nothing about gradients
from different inputs or Adam-preconditioned steps. Compare the Metal
adjoint to a recursive Cayley-Dickson reference and check the Gram
identity. Keep seed 107, 122144 FP32 parameters, 48000 updates and the
paired R161 acceptance rule. The alternate short fitting study would
require untouched training documents, so it is deferred.

Reject R181. Training 606.17 s, 425.5 MiB sampled RSS. Final digest
`904babc20d176abfc0b103b66f3a6c1086d87b7fc03c12672c7321539b922c1a`.
Guarded reload: 2.073520190 BPB, +.004513 [.000351,.008674] vs R161,
17/45 wins. +.172116 vs R104, 0/45 wins. First 512 FP64 max TV
3.767e-6, zero flips. R87 unrestricted 0/2048, choice 510/2048,
zero strict groups. Both guarded checks passed.

## R182: local fitting and transfer after untying all four FFNs

The same training cache contains 814396 unused tokens. Reverse replay
verified complete documents after offset 98304421; 684 eligible after
document exclusion and alignment. Take one aligned window per document,
order by full text hash, reset R161 for each pair. Freeze all non-FFN
weights. C keeps sharing; U releases all FFN matrices from exactly the
same expanded values. Both take eight full gradient steps on A, each
of length .001 times initial expanded FFN norm. B only enters scoring.
No weights saved. Separate guards passed (`r182.log`, `r182wide.log`).

| pairs × docs per side | a = C−U on A | b = C−U on B | 2b−a |
|---|---:|---:|---:|
| 32 × 4 | .64832 [.63377,.66280] | −.04916 [−.05574,−.04301] | −.74664 [−.76576,−.72684] |
| 10 × 32 | .30146 [.29641,.30687] | −.04120 [−.04475,−.03652] | −.38386 [−.39164,−.37695] |

Nats per token, 10000 paired resamples, Bonferroni 95% within each
run. Larger batches reuse documents and have only ten pairs. Untying
improved local fitting but lost on other documents relative to C.
This cannot predict the effect of untying from initialization or
updating on fresh batches throughout training.

## R183–184: separate reuse and fit magnitude

R183 partitions the same 684 documents into 19 disjoint blocks of nine
four-document batches. Both schedules start with the same gradient step.
Use eight distinct A batches or repeat the first eight times. Score only
the ninth batch B, after step eight. C−U in B nats/token:

| schedule | C | U | C−U, simultaneous 95% |
|---|---:|---:|---:|
| fresh | 3.638171 | 3.643825 | −.005654 [−.008941,−.002496] |
| repeat | 3.651220 | 3.704013 | −.052794 [−.063526,−.042269] |

Paired interaction +.047139 [.037002,.057153]. Changing batches
substantially narrows the deficit; C still wins at equal step length.

R184 uses the original 32 pairs of four-document batches. The Walsh
expansion L is an isometry, so compact gradient dot products equal
expanded gradient dot products projected by LLᵀ. For each arm report
`dot(gB,gA)/dot(gA,gA)` and B loss reduction when A loss drops .01
nat/token (A-only doubling bracket and bisection, tolerance 5e−6).
U−C slope −.001021 [−.003212,.001114]; finite gain −.00000987
[−.00003187,.00001150] nat/token. Neither resolves a directional effect.
Both experiments reuse training documents and R161, with 10,000 paired
resamples and Bonferroni correction within each experiment. Separate
guard passes: `r183.log`, `r184.log`. No weights exported or validation
scores computed. These local effects do not establish full-training BPB.

## R185: output-space correction before Adam

Use proposal B from the shared board. Keep R161 initialization, partition,
architecture, data order, schedule and inference. Let H denote first FFN
SwiGLU activations, G the dense down gradient, P the Walsh isometry and
E = G − PPᵀG. Reuse H and the upstream derivative from the single training
pass. Compute r = Pᵀ(HᵀHE), Z = H(Pr), and feed PᵀG + αr into Adam, where
α = ‖r‖²/‖Z‖² (zero for zero denominator). Since ⟨HE,Z⟩ = ‖r‖², this
minimizes ‖HE − αZ‖² along r. The guarantee concerns this batch and the
raw update only. Adam rescaling can change the direction.

Check the correction with an independent FP64 block projection and line
search formula; verify loss, all other gradients and zero case. Compare
only the reloaded 48,000-step endpoint with R161. Require the paired
45-block bootstrap 95% upper limit for ΔBPB to be negative.

R185 rejected. Reload 2.079527149, +0.010520 [0.005966,0.015455]
vs R161 (13/45 improved), +0.178123 vs R104 (0/45). 633.86 s, 423.2
MiB sampled RSS. FP64 max TV 2.635e−6 on 512 positions, zero flips.
Unrestricted R87 0/2048, choice 516, strict zero. Separate guards passed.

## R186: balanced group perturbations

Proposal A: R161, uniform four positive and four negative signs per layer
and step, broadcast over the batch. Multiply the eight hidden groups by
1 ± 1/8, linearly annealing amplitude to zero over the last 8000 steps.
For fixed group contributions y_i the exact output variance in squared
norm is Σ‖y_i − mean(y)‖²/56 at full amplitude. No cross-entropy guarantee.
Use the same endpoint and paired acceptance rule as R185.

R186 rejected. Reload 2.080689080, +0.011682 [0.007088,0.016377]
vs R161 (12/45 improved); +0.179285 vs R104 (0/45). 602.54 s, 422.2
MiB sampled RSS. Separate guarded training and audit passed including
gain indexing, exact finite variance, value-side gradient equivalence,
clean endpoint and FP64 max TV 2.499e−6 (512 positions, zero flips).
R87 vocab 0/2048, choice 482, strict zero. Both experiments used one
seed and reused development data; intervals capture block variation only.

## R187: rotate before or after SiLU

Keep the four independent R161 FFNs at 13,824 parameters each. For gate
and value preactivations a,b, rotate adjacent coordinates by π/4 with R.
Write f = SiLU and use the following features before the usual down map:

    control: (f(a) + Rᵀ R f(a)) ⊙ b / 2
    wide:    (f(a) + Rᵀ f(Ra)) ⊙ b / 2

The control equals R161 in real arithmetic. MLX may reuse repeated SiLU
expressions, so measured compute equality is not assumed. The wide arm
uses 768 scalar nonlinear responses with 384 output coordinates. Since
f(t) = t/2 + t tanh(t/2)/2, the odd term cancels in the difference.
For column inputs (u,v), rotating gives (u−v,u+v)/√2. The second coordinate
of Rᵀ(Ra)² is √2 uv (elementwise square). Thus the new gate contributes
mixed quadratic terms, while the leading term after multiplying by b is
identical. This changes cubic and higher interactions in the FFN without
creating independent weights.

Training-only screen: two sequential seed-107 runs on the same 48,000
updates, one worker. Compare final mean nats/token on one aligned 64-token
window per eligible document in the unused training suffix (684 documents
reused from R182). Do not save models or score validation. Proceed only if
the upper 95% paired document bootstrap bound (10,000 draws) for wide
minus control is negative. The interval does not cover seed uncertainty.

R187 stopped at the screen. Control 3.667693333 nats/token (1050.26 s),
wide 3.669116693 (1067.00 s), paired difference +0.001423360
[−0.00687138, +0.00981003], 335/684 documents improved. Neither benefit
nor harm is resolved. The guard passed, including independent FP64
rotation, control identity, intervention, causal scan gradients and
suffix replay. Sampled worker peak 575.2 MiB. No validation BPB.

## R188: fix value scale and add cross-group reads

For F(x)=D[SiLU(Ax) ⊙ Bx] use a full 96-square A, four 24-square
blocks in D, and B with unit diagonal, 23 trainable within-block entries
and one from the next block per row. Total 9216+2304+2304=13824 per
layer. Initialize free B entries at SD 0.5/√24 and D at 0.28/√30.
MLX expands compact arrays once per update; FP64 uses blocks directly.

At A=B=D=I suppose a parameter variation vanishes for all real x.
In the meromorphic extension near x_i=iπ, the double pole of SiLU′
forces δA_i x to vanish on that hyperplane, hence δA_i=0. The remaining
simple pole gives x_i δD[:,i]+e_i δB_i x=0. Since δB_ii=0 both variations
vanish. Finitely many real evaluation points therefore witness full
parameter rank; analyticity gives generic local independence for an
isolated layer on unrestricted inputs. Conditioning on learned inputs
remains unknown.

Seed 107, fixed 48,000 steps, 429.39 s and 424.9 MiB sampled RSS.
Reload 2.089318622 BPB, +0.020311 [0.015909,0.024887] vs R161 (5/45
improved), +0.187914 vs R104 (0/45), 9.360% above R131. Reject.
Changing hidden width from 384 to 96 confounds attribution to the scale
constraint. Both guarded jobs passed; first 512 FP64 max TV 3.566e−6,
zero flips. R87 vocabulary 0/2048, choice 492, strict zero.

## R189: realized FFN parameter participation

On 64 distinct training suffix documents (4,096 shifted positions), hold
each FFN input fixed and measure its output derivative J with respect to
the layer's 13,824 free coordinates. Use G=JᵀJ/4096. Estimate tr(G)²
from distinct pairs of 128 shared Rademacher probes and tr(G²) from mean
‖Gv‖². Their ratio can be biased. Guarded finite differences and the
quadratic form identity passed. The 64-probe prefix was a sensitivity check.

| FFN | Input source | layer 0 | 1 | 2 | 3 |
|---|---|---:|---:|---:|---:|
| R161 | R161 |1926|3040|4133|2076|
| R188 | R161 |1041|1418|1769|760|
| R161 | R188 |3418|3072|3712|2380|
| R188 | R188 |666|900|736|232|

R188 has lower participation in all matched comparisons. This statistic
depends on scaling, coordinates and activations. The smallest singular
values, exact rank and effect on language quality remain unresolved.

## R190: condition down updates at initialization

Use the original first shifted training batch at seed 107. For each R161
FFN form the 384-dimensional down design Gram G shared by 12 columns.
With μ=tr(G)/384 and LLᵀ=G/μ+0.1I, set F=L⁻ᵀ. Applying Adam to Fᵀ∇W
then folding the update through F implements W=FΘ in exact arithmetic.
The transformed Gram has eigenvalues μλ/(λ+0.1μ). Initial participation
rose from 321/334/329/333 to 383.4/383.5/383.5/383.5 per column.
These are initial, down-only statistics. The four fixed maps occupy
2.25 MiB during training. Export only original R161 coordinates. Require
negative paired 95% upper bound vs R161 at the 48,000-step endpoint.

Reject: reloaded 2.073262756 BPB, +0.004255 [0.000159,0.008507] vs
R161 (17/45 improved), +0.171858 vs R104 (0/45), +8.520% vs R131.
600.78 s, 602.8 MiB sampled RSS. Training and separate reload guards
passed. First 512 FP64 max TV 2.505e−6, zero flips. R87 unrestricted
0/2048, choice 488, strict zero. Initial conditioning did not predict
better BPB; persistence of the spectral change was not measured.

## R191: ordered group pairs

Give each ordered pair of 12-dimensional groups (i,j) six hidden units.
Read gates from i and values from j. Write into group (i+j) modulo 8,
then apply the normalized Walsh transform across output groups. This
costs 64×6×(12+12+12) = 13,824 independent FP32 scalars per layer.
For a single post-mixing output, the even part under input negation
of each term is half a product of linear forms since SiLU(t)−SiLU(−t)=t.
The two orientations give 12 rank-one terms per unordered pair. Any
12×12 bilinear block can therefore be represented for that scalar,
simultaneously over all distinct pairs. Output coordinates share
the factors, so the result does not extend to arbitrary output tensors.
Compare the fixed seed-107 endpoint with R161 using the same paired rule.

Reject. 591.99 s, 425.0 MiB sampled RSS. Reload 2.079692369,
+0.010685 [0.006081,0.015176] vs R161 (11/45 wins), +0.178288 vs
R104 (0/45). First 512 FP64 max TV 2.840e−6, zero flips. R87
unrestricted zero, choice 501, strict zero. Both guarded runs passed.

## R192: transfer of a normalized FFN gradient

Randomly pair the same 64 training suffix documents into 32 ordered
pairs. At frozen parameters take the unit negative gradient of A's mean
NLL for one FFN. Measure the norm of its linearized FFN output change
on B and first-order NLL decrease on B. Compare to 64 random per-position
sign patterns and their negatives (identical response norms, exactly zero
mean signed decrease). Bootstrap pairs 10,000 times, marginal 95% intervals.
No updates. R188 has 96 hidden units; R161 and folded R190 have 384.

R161 response excess by layer: 1.095, 0.380, 0.509, 0.148 (first three
intervals exclude zero). Corresponding decreases: −0.000585, 0.000901,
−0.000959, −0.000471 nats/token per unit step, all intervals include
zero. R188−R161 decrease intervals also all include zero. R190−R161
layer 2 +0.002591 [0.000091,0.005203] is exploratory given multiple
comparisons. No evidence here that R188 has worse first-order transfer.
Guard, shifted NLL, zero intervention and first-pair full gradient checks passed.

### R193: last-layer nonlinearity at matched training loss

Reset R161 for each of 32 disjoint hash-ordered groups from the unused
training suffix. Fit 16 documents, evaluate four others, 64 positions each.
Compare the last FFN and its fixed parameter tangent, preserving nonlinear
downstream prediction. Check initial gradients, shifted loss and FP64 oracle.
Take normalized steps of 0.001 times the initial parameter norm, bisecting
the first crossing of 0.05 nat/token improvement (64-step cap). Both arms
averaged 7.375 steps, maximum matching error 9.73e-6. Other-document NLL
3.72340536 vs 3.72340732, difference −1.96e-6, paired bootstrap 95%
[−1.11e-5,+7.28e-6], 17/32 wins. This difference is smaller than the
matching tolerance. No detectable advantage here. No probe weights saved.

### R194: multi-output cross-group rank

For the even part of SwiGLU, SiLU(g)−SiLU(−g)=g makes each contribution
half the product of the gate and value projections. Flatten coefficients
for input groups 0 and 1 into a 144 by 96 matrix. R191 uses six units in
each orientation, both writing to output mode 1, so rank is at most 12.
R194 applies a normalized order-eight Walsh transform to value inputs.
For each output mode m, gate group i in {0,1} accesses the opposite input
via value group (m−i) mod 8. Each mode has twelve available units. Assign
distinct monomials across the 96 units, and the twelve output coordinates
in each mode, setting unused units to zero. This gives rank 96 for this
group pair. Other pairs can change simultaneously.

First preflight stopped before training: the expansion lost the mode flag
when converting to the Walsh base. Capture it earlier. Fresh guarded retry
passed unchanged FP64 tolerance (TV 7.05e-8), adjoint and causal checks;
all four layers attained rank 96 at initialization. Same R191 training
protocol, 122,144 FP32 weights. Compare to R191 and R161 on reload.

594.32 s, 422.4 MiB sampled RSS. Fresh guarded audit of
`8291500dc4dd9f8ee6e951e1d02159bb6039d5f3b47f84bf88bd9174998538a7`:
2.079495660 BPB. Difference vs R191 −0.000197 [−0.004527,+0.004064],
24/45 blocks improved; vs R161 +0.010488 [+0.006483,+0.014478], 10/45;
vs R104 +0.178091, 0/45. First 512 FP64 max TV 2.462e-6, zero flips.
R87 unrestricted 0/2048, four-choice 522/2048, no strict groups. Reject.
Full rank on a single pair does not ensure independent control across pairs.

### R195: cross-pair coupling

Use 16 unused training documents and each model's own fixed layer inputs.
For each of 28 unordered group pairs use the even bilinear component only.
For independent Rademacher arrays a,b over 64 positions and 96 outputs,
E[(aᵀJp Jqᵀb)²] = ‖Jp Jqᵀ‖²_F. Use 64 draws per document and layer,
sharing draws across pairs and models. Ratios of estimated sums can be biased.
The first two checks mixed FP32 gradient recomputation with squared Gram
precision. Check recomputation separately and compare FP64 dot products
to einsum on identical inputs. Fresh guarded rerun passed.

Off-diagonal share, R194 minus R161, averaged over four layers:
−0.017096 [−0.020577,−0.012801], paired document bootstrap. Disjoint pairs
account for 21.6–43.0% by layer in R161, zero in R194 because the gate
groups have separate parameters. R194 has 71.0–74.3% on pairs sharing one
group. No support for higher total coupling as the explanation for R194.

### R196 and R197: independently writable edges

Start from the same R161 function. Regenerate the four initial down maps
from seed 107 (72 KiB compact fixed arrays). Learn zero-initialized deltas:
R196 maps hidden group g, unit j to output group (2g+j) mod 8. For fixed j
the offset g+j visits all eight Walsh coefficients once. Each output
receives 48 independently writable edges. R197 uses the original Walsh
map on deltas. Both preserve delta Frobenius norm and 122,144 trainable
FP32 parameters. Same 48,000 steps. Require the paired 95% upper bound
on R196 minus R197 BPB below zero to support independent edits.

Separate guarded training and frozen audit passed. R196 620.93 s / 426.9 MiB
and R197 609.97 s / 421.0 MiB scored 2.070818608 and 2.074033134. Difference
−0.003215 [−0.008278,+0.002005], 25/45 blocks improved; criterion missed.
R196 minus R161 +0.001811 [−0.002777,+0.006452], minus R104 +0.169414
(0/45). Both unrestricted R87 counts zero. First 512 FP64 maximum TV
4.73e−6 and 2.99e−6 with no argmax changes. Retain R161.

### R198: random orthogonal output subspaces

Keep R197 initialization and protocol. For each layer and unit index j,
partition a seed-198 Haar orthogonal matrix into eight column blocks of
size 96 by 12. Each hidden unit writes through its own block. For fixed
activations h,k independent of the draw, t_g=h_g k_g at j, the centered
output kernel is Q diag((t_g−mean(t)) I12) Qᵀ. Its squared Frobenius norm
is 12 times the sum of squared deviations. Independent zero-mean terms
add in expectation across j. Trained activations can depend on Q.
Require the paired 95% upper bound vs R197 below zero. The FP32 frame
cache adds 6.75 MiB during training, excluded from checkpoint size.
The initial precheck rejected the Walsh fallback before any optimizer
step. Capture the frame array before reducing the partition to a mode
string. On retry all four layer comparisons passed unchanged tolerances.

Guarded training 611.09 s, sampled worker RSS 443.5 MiB. Separate guarded
reload 2.074341838 BPB; vs R197 +0.000309 [−0.004307,+0.004872], 24/45;
vs R161 +0.005334 [+0.001573,+0.009090], 18/45; vs R104 +0.172937,
0/45. R131 excess 8.576%. First 512 FP64 max TV 2.91e−6, zero flips;
R87 unrestricted 0/2048. Reject the extra frame cost.

### R199: equivalent parameterizations diverge during warmup

For the linear Walsh expansion L, R197 computes L(W0)+L(D) and R161
computes L(W0+D). With zero initial D and Adam without weight decay,
translation preserves gradients and updates in exact arithmetic.
Fresh guarded replay of the first 512 training batches passed. Folded
initial weights matched exactly. First moments differed from step 1,
loss from step 3 (intermittently). Maximum down-weight differences:

| Step | Same R197 state, two expansions | Separate trajectories |
|---:|---:|---:|
| 1 | 3.73e−9 | 3.73e−9 |
| 256 | 3.73e−9 | 1.86e−6 |
| 512 | 7.45e−9 | 6.88e−3 |

At 512 the largest folded parameter gap was 0.120266 and the minibatch
loss gap was 0.001446 nats/token. This establishes early FP32 sensitivity,
without isolating the source of every rounding difference or explaining
the full 48k endpoint gap. Block bootstrap intervals condition on trained
weights; they do not cover training variance. No validation or saved model.

### R200–201: two-stage FFN screen

In each R161 layer, split the 384 hidden units by parity within each
group. Denote the even and odd partial writes by A and B. With x the
normalized FFN input, compute A(x) + B(x + λ A(x)). At λ=0 the two
partial outputs sum to the original FFN in exact arithmetic. The first
derivative in λ at zero is J_B(x) A(x), a new interaction across halves
with no extra weights. There are still 13,824 learned coefficients per
FFN and 122,144 total. The two partial projections use the same total
matrix multiply count in scalar MACs, with a serial dependency at λ≠0.

Use constant λ=0.25 for R200 and zero for R201, omitting the suggested
ramp so that training and inference use the same function. Retain the
original seed 107, 48,000 updates and fixed endpoint. Require a lower
reloaded BPB than both R201 and R161 to advance to seed replication.
Single-seed results cannot establish a robust improvement. Independent
FP64 checks use full projections with complementary hidden masks. Before
training compare λ=0 outputs and input gradients against the unsplit FFN
and verify that coupling changes the output.

Both training runs and the separate locked audit passed their fresh
guards. R200 713.23 s / 430.3 MiB and R201 711.90 s / 423.8 MiB scored
2.066393916 and 2.069934081 on reload. R200 minus R201 −0.003540
[−0.008916,+0.001632], 25/45; minus R161 −0.002614 [−0.008126,+0.002791],
27/45. R200 minus R104 +0.164990 (0/45), excess over R131 8.160%.
First 512 max TV against FP64 6.92e−6 and 2.47e−6 with no argmax
changes. Both R87 unrestricted and strict counts zero. Switching off
coupling after training raised R200 to 2.699267375 (+0.632873,
[+0.612067,+0.656135]). The model relies on coupling; the ablation
does not estimate the benefit over training an uncoupled model.

### R202: paired replication

R202a/b/c repeat R200/R201/R161 respectively with initialization seed
202 for both parameter generators. Keep the tokenizer permutation,
frequency partition, data order, schedule and fixed 48k endpoint.
Require identical initial parameter arrays across the three modes.
Stop promotion if either control matches or beats the coupled model.
Passing this second screen still requires additional seeds for adoption.

All three guarded runs and the fresh frozen audit passed. Each SHA matched
the final replay. Times exclude validation and restarts.

| seed 202 | BPB on reload | training s | sampled RSS MiB |
|---|---:|---:|---:|
| a, coupled | 2.071014922 | 707.33 | 430.5 |
| b, split zero | 2.077196182 | 706.73 | 424.0 |
| c, unsplit | 2.076194137 | 603.78 | 425.1 |

a−b −0.006181 [−0.010606,−0.001437], 31/45 blocks improved;
a−c −0.005179 [−0.010284,+0.000141], 27/45. The coupled FFN passes
both point comparisons for both seeds. Intervals resample validation
blocks conditional on a checkpoint; they omit initialization uncertainty.
Training a took 17.2% longer than c. Removing coupling after training
raised a to 2.648784141 (+0.577769). First 512 positions: maximum TV
against FP64 under 2.82e−6 for each, no changed winners. All three had
zero unrestricted R87 hits. a lost 45/45 to R104 (+0.169611) and had
8.402% excess BPB over R131. Retain as an experimental branch.

### R203: three-stage coupling

Split the even path into C and D at indices 0 and 2 modulo 4. Compute
`u=C(x); v=D(x+μu); y=u+v+B(x+λ(u+v))` with μ=λ=1/4. The mixed derivative
at zero coupling is `J_B(x) J_D(x) C(x)`. Each unit still runs once.
Seed 107 must beat both R200 and R161 on reload to justify replication.
The adjacent-only parallel alternative discards all but one source per
odd unit and needs separate evidence that those pairings are useful.

First preflight stopped before training (TV 0.002005): conversion to
the Walsh layout dropped μ. Capture both coefficients before conversion.
The fresh run passed the unchanged FP64 threshold, explicit coefficient
check, μ=0 recovery of R200 outputs and input gradients, and intervention.

R203 finished in 741.13 training seconds, 432.8 MiB sampled RSS. The
separately guarded reload of `f3dbce5679f89e02ef68b9c836b68272e9fe33131faf5dc5d76aee4d2ef9081c`
scored 2.067028749 BPB. Paired differences (95% block bootstrap):

| reference | R203 − reference | interval | blocks won |
|---|---:|---:|---:|
| R200 | +0.000635 | [−0.005441, +0.007049] | 20/45 |
| R161 | −0.001979 | [−0.006388, +0.002465] | 26/45 |
| R104full | +0.165624 | [+0.157399, +0.174860] | 0/45 |

Missed the screen. Keep R200. Relative excess over R131 was 8.194%.
First 512 positions: max FP64 TV 2.974e−6, no argmax changes, μ=0 vs
two-stage execution of these same weights max TV 3.875e−6. R87 unrestricted
0/2048, forced choice 496/2048, zero strict groups in either mode.

### R204 — pack the two R200 halves in Metal

For hidden index `h`, place the unit at `192*(h%2)+h//2`. Within each
half place gate columns before value columns. Use the same addresses for
the adjoint gather. No edges are removed: the first write receives both
the direct gradient and one quarter of the second stage's input gradient.
The scalar expression and all 122,144 trainable FP32 coefficients are
unchanged. The original layout remains the independent scan reference.

Guarded `r204.log`: on the first training batch with nonzero readouts,
maximum absolute differences in probabilities, loss and each layer's
input gradient were zero; compact parameter gradient difference was
2.0955e−9. After 64 warmup steps, 32 alternating-order pairs of 16 Adam
steps each, synchronized per block, gave 14.906 vs 14.463 ms per step
(medians), 32 wins, median speed ratio 1.03130 [1.02910, 1.03294].
The bootstrap samples paired blocks in one session. This measures short
run throughput; Adam can accumulate the observed FP32 differences.

Full training and independent reload each passed fresh guards. Seed 107,
48,000 steps: 689.876 s vs R200 713.234 s (3.28% less time, single runs),
430.9 MiB sampled RSS, 494,668 bytes including the 128-byte partition.
SHA-256 `988940a992938f64f9f75d6dd95bd44a4d7279ef799bc2cca44cac3c419b14b5`.
Reload BPB 2.066055911. Paired block bootstrap on reused validation:

| reference | R204 − reference | 95% interval | blocks won |
|---|---:|---:|---:|
| R200 | −0.000338 | [−0.004571,+0.003949] | 23/45 |
| R161 | −0.002952 | [−0.007388,+0.001799] | 26/45 |
| R104full | +0.164652 | [+0.156315,+0.173896] | 0/45 |

Excess over R131 8.143% [7.652%,8.628%]. FP64 max TV 3.1934e−6,
zero flips on the first 512 positions. R87 unrestricted 0/2048, choice
492/2048, neither had a strict group. Adopt the layout for speed only.

### R205 — gate and value sensitivity

Frozen R204, 684 unique documents from the unused training suffix, split
by alternating sorted document hashes. One aligned 64-target window per
document. In all four second stages, change the gate/value inputs to
`x+gu` and `x+vu`. On the first 342 documents, `(16g,16v)` and BPB:
`(4,4)` 2.076785, `(5,3)` 2.104996, `(3,5)` 2.107927, `(5,5)` 2.124496,
`(3,3)` 2.120166. Neither constant-sum change won. Per protocol leave
the other half unscored. Guarded `r205.log` passed uniform-control,
causality and intervention checks. This tests sensitivity after training.

### R206 — conditional output directions

Retain R204's `u=A(x)` and `v=B(x+u/4)` and write `u+v+(u*v)/4`
elementwise in each layer. For one second-stage hidden scalar with
down vector w, the matrix of output derivatives across inputs becomes
`diag(w)(ones+U/4)` where columns of U are first-stage writes. When
every entry of w is nonzero this has the rank of `ones+U/4`, potentially
above one. This is a local sensitivity statement. It adds no learned
coefficients. Screen seed 107 against R204 after 48k steps; run a
seed-202 paired replication only if the reloaded point estimate wins.

Guarded `r206.log` and separately guarded `r206audit.log` passed.
Seed 107 took 704.11 s (430.8 MiB sampled peak RSS), SHA-256
`1ca985567dac002dd2cded7daa9a66d05081422332a4e6abe81efcafff2f39e6`.
Reloaded BPB 2.067551484, +0.001496 against R204 (20/45 blocks improved;
paired 95% interval [-0.003551, +0.006424]). Skip seed 202. Removing
the product after training raised BPB by 0.394746 to 2.462297, showing
dependence without a demonstrated improvement over retraining without it.
Against R104 the gap was +0.166147 (0/45), and relative excess over R131
was 8.221%. FP64 max TV 3.371e-6 on the first 512 positions, zero argmax
changes. R87 unrestricted 0/2048, four-choice 481/2048, no strict groups.

### R207 — ring gates with a fully independent down projection

At each of four layers, unit i multiplies input i by SiLU of a learned
projection of the next 48 coordinates modulo 96. The 4,608 gate weights
leave 9,216 free down coefficients. On each adjacent pair of basis
vectors summed together, only the earlier unit can fire. Nonzero first
lags therefore permit interpolation of 96 arbitrary output vectors on
these constructed points. This changes hidden width (384 to 96) and
removes the cascade, so the effect of ring support alone is unidentified.

Guarded `r207.log` and independent `r207audit.log` passed: seed 107,
48,000 updates, 421.61 s, 424.2 MiB sampled peak RSS, SHA-256
`b6c56211478901c8a41bd5c1bce3741b6298291caac100539f01c275c82ae8f8`.
Reload 2.087974170 BPB, +0.021918 vs R204 [0.017165, 0.026469], 6/45
blocks improved, +0.186570 vs R104 with zero wins. FP64 first 512 max
TV 2.237e-6, zero flips. R87 unrestricted 0/2048, choice 499/2048,
zero strict groups. Reject for quality despite 38.9% shorter training;
skip seed 202.

### R208: recover value scales for learned coupling

At each layer a compact value column `v` appears in eight Walsh copies.
Each copy's hidden activation is linear in this column. Scaling it by
`a` and scaling the corresponding down rows by `1/a` leaves the FFN
unchanged, including the input to the second stage. Use signed norm
`r` chosen so the last element of `v/r` is nonpositive. Store
`sqrt(8) v[:-1]/(r-v[-1])` and multiply the down rows by `r/sqrt(8)`.
The inverse chart maps `t` (stored coordinates divided by `sqrt(8)`)
to `sqrt(8) [2t, ||t||²-1]/(1+||t||²)`. This omits the north pole
and preserves the typical initial column norm. Adam updates can change.

Spend the recovered 48 scalars per layer on two coefficients for each
of 24 second-stage groups, shared across the eight Walsh copies. Gate
and value separately read `x + coefficient * first`, initially at 0.25.
The implementation uses distributivity for parallel projection. Compare
the fixed seed-107 endpoint to R204 first. Stop if it does not improve;
otherwise require a same-chart fixed control and replication at seed 202.

Training and independent reload passed separate guards. Final SHA-256
`bfb9538ac80a8cbe22b65a7fd3ba5e3e3a7126d598a1a4cece449479109cd936`,
808.87 s, 435.7 MiB sampled worker peak. Reload 2.066869290 BPB,
R208 minus R204 +0.000813 [−0.003777, +0.005328], 23/45 blocks won;
minus R104 +0.165465, 0/45. Excess over R131 8.185%. First 512 FP64
max TV 3.023e−6, zero flips. R87 unrestricted 0/2048, choice 507/2048,
both strict 0/512. Stop at seed 107. This joint change cannot isolate
the effect of coupling from that of the optimizer coordinates.

### R209: remaining gap after releasing the FFNs

Two seeds (107, 202), three fresh runs per seed. Compare R204 (122,144),
U (509,216), and the R104 architecture (539,344). U starts from exact
copies of R204's expanded gate, value and down maps, then updates each
entry independently. All other compact projections keep their original
parameterization. Both use R204's schedule. The R104 arm uses its own
schedule with the new seed. No pretrained weights enter this experiment.

Use the first 47,488 batches for updates and freeze for the next 512
training batches. Export no weights. Require positive R204 minus R104
in both seeds before interpreting the primary U minus R104 comparison.
Resample 64 contiguous eight-batch blocks in pairs 20,000 times. Use
97.5% intervals for each of two seeds (Bonferroni). Both lower bounds
above zero indicate a remaining gap; both upper bounds at or below zero
demonstrate parity or better under this recipe. Otherwise inconclusive.
This measures the combined effect of releasing constraints and changing
Adam coordinates. It cannot bound all possible compressed FFNs or
qualify as a validation result.

R209 passed the guard and all six path checks. Peak sampled RSS 461.5 MiB.

|Seed|R204|U|R104 architecture|U minus R104 (97.5%)|
|---|---:|---:|---:|---|
|107|2.053903|1.943320|1.892558|+.050762 [.047972,.053846]|
|202|2.059657|1.941048|1.895974|+.045073 [.042076,.048638]|

Both comparisons pass the positive-gap rule. Releasing FFNs recovered
68.5% and 72.5% of the observed gaps. The remaining gap includes all
other architecture and schedule differences.

## R212: output-only control

R111 changed just the decoder transform; its rank-96 quadratic lift
kept the original trainable count. Here start from R131 seed 107 with
the same independent input table initialization, 384-wide FFNs, Adam
schedule and training suffix protocol as above. A uses native 40-column
output, B appends zero projection columns and fixed Gaussian decoder
columns, C learns those same extra columns. B and C both multiply at
width 96. The 56 extra directions cost 68,096 trainable FP32 entries
in C (785,104 total); A and B learn 717,008. Report B−A for arithmetic
and C−B for capacity plus optimizer coordinates, paired 97.5% intervals
as above. Require C−B upper bound below zero for a positive screen.
All shared weights train; only initialization is held equal. No export.

The three-arm screen passed. Training suffix BPB A 1.901065052,
B 1.902608574, C 1.855724999. B−A +.001544 [.000039,.003043];
C−B −.046884 [−.048458,−.045262]. B retains fixed random decoder
columns with zero projection. B−A includes implementation effects
from changed shapes and concatenations; it cannot isolate rounding.

### R212full: separate 48k retraining and frozen audit

Restart C from scratch for 98,304,000 targets and compare the fixed
endpoint on 103,680 validation tokens (262,007 bytes). 582.43 training
seconds, sampled worker peak 411.4 MiB, 3,146,526-byte NPZ, SHA256
`ffbeb12adbcc19a6bac8695e19e5849bfe62f243c9bfa6bc911576211a4b6ea8`.
Reloaded 1.855840297 BPB, minus R131 −.054649 [−.059086,−.050495],
minus R104full −.045564 [−.049409,−.041595], 45/45 blocks improved
for both comparisons. Paired 95% intervals cover validation blocks,
not retraining variation. Only the suffix screen includes padded B.
The centered decoder rank at relative tolerance 1e−5 rose 40→96
while its spectral participation fell 10.85→8.90. Participation for
the composed field projection rose 16.73→20.31. R87 0/2048 unrestricted,
506/2048 four-choice and no strict groups. Independent FP64 maximum
TV 1.516e−6, zero flips over the first 512 positions. Screen, training
and audit passed separate guards. Single seed, reused development data.
This is a capacity control, 785,104 parameters versus the 122,144 goal.
