# R58: a budgeted depth experiment

For a common forced depth d write L_d for sequence negative log
likelihood. Draw d uniformly in {0,...,16} independently of each batch.
The forward/backward sufficient statistics of that forced model are
unbiased for the average of the 17 sets of statistics at current weights.
Only the depth objective is sampled: inside each filter we keep all
sites, routes and histories. A nonlinear M-step on moving statistics
does not inherit unbiasedness or a monotonicity guarantee. This is a
different training objective from R55's four Gibbs-weighted losses.

For adaptive inference use the first read as a compulsory probe. Let
p be the predictive site marginal, q=pP. Use KL(q||p) for routing.
Measure directional contraction using the initial site prior offline;
the deployed policy must never inspect the target. Use train-only
features and learn a mixture of depth experts by EM. For tag b and
training likelihoods l_td the conditional responsibilities are
`r_td ∝ w_bd l_td`; update w by smoothed normalized responsibilities.
The calibration prior is fixed during fitting. Select the rounded
posterior mean depth of the bin (squared-error decision without an
explicit time penalty), then reevaluate the actual time filter.
Report fixed policies alongside the learned policy.
Measured invocation time includes scheduling. Do not infer speed from
nominal depth alone.

### Analytical endpoint added after the 144-depth scan

Write P=D+UV, with diagonal D and four columns in U. Stationarity
gives p=pUV(I-D)^-1. Set W=V(I-D)^-1. Solve r=rWU with sum r=1,
then normalize rW. For numerical stability solve instead for route
probabilities conditional on leaving the diagonal: J=(I-D)^-1 U.
J and V can be row-normalized by moving row scales from V into U
before forming J. The embedded route chain VJ is 4 by 4. Its stationary
row r gives p proportional to rV/(1-D). Strict positivity ensures
uniqueness. At infinite depth all starting sites have the same observation
likelihood. The outer posterior therefore receives no token evidence from
that step; the prefix table still changes with the observed input.
Compare this endpoint separately from the finite 1–16 policy.

## Results and reproduction

`python -m scripts.srn_deep DATA NEW` trains a fresh R58 model;
`python -m scripts.srn_horizon NEW` scans 0–144 and
`python -m scripts.srn_adaptive NEW` fits a new `adaptive.pt`
(exclusive creation). NEW is a child of DATA. In the shared workspace
all four jobs used the guarded `nano_research.py` entry points
`r58deep`, `deep-horizon`, `deep-adaptive`, and `adaptive` (R56-M).
All passed integrity checks including applicable dense likelihood,
rejection counts, causal decisions, weight reload and stationary agreement
with 2048 dense steps on a fixture. These checks cover the exercised paths.

Same 2,097,152 training targets, one seed. R58 training took 28.25 s
on M3 MLX (sampled RSS 607 MiB). The 4-column reference clock is uniform;
the deep objective bypasses it. Calibrate each frozen model separately on
the final 32 training batches with its own reference clock. Fit 9 KL
quantile bins × 16 choices with 64 EM iterations. Only observed targets
in the training replay enter the fit. This estimates mixture preference,
not a calibrated predictor of future loss reductions. The adaptive path
selects depth once after the first read; it never reevaluates the decision.

|WikiText-2 validation, 65,405 bytes|R56-M BPB|R58 BPB|R58 seconds|
|---|---:|---:|---:|
|1|2.771639|2.876652|0.227|
|8|2.740594|2.733482|0.556|
|16|2.745816|2.703389|0.921|
|adaptive|2.737866|2.707499|1.819|
|stationary|2.752610|2.687171|0.147|

Adaptive mean depth 10.76 / 13.65. Active-row indexing costs more than
fixed-depth reads. Timings are one batched CPU FP64 teacher-forced pass;
stationarity permits parallel evaluation across positions. These numbers
are not autoregressive generation latencies. At row ends the median
subdominant eigenvalue magnitude is .94585 / .94379 (1% modal decay in
83 / 80 iterations, not uniform TV bounds). R58 median 1% TV sufficient
bound is 85 across all positions. Best observed fixed depth 144 (2.687180);
the tail bound did not certify a global optimum. Stationarity outperforms
all scanned depths while losing the starting site, consistent with a
stronger prefix-based predictor. This result does not demonstrate chain
reasoning or preservation of initial state. No CORE run.

## R58 compact matched-budget run

Pass `--compact` to `scripts.srn_deep` to use 16 sites, five controllers
and four routes. R58's 96 × 2 becomes 16 × 5; both dimensions changed.
122,720 stored scalars include a fixed 64-entry reference clock.
The optional policy adds 8 cutoffs, 144 mixture coefficients and 9 integer
decisions. With all 122,881 entries, the difference from the local
122,922-parameter d2 GPT is 41 entries. This is a scalar budget comparison;
the stationary endpoint itself ignores the outer time-state parameters.

Same train positions, BPE digest, depth schedule and validation as R58.
Fresh compact run: 9.45 s training, 78.16 MiB MLX peak, 646.9 MiB sampled
process RSS. BPB at 0/8/16/144: 2.942535/2.777456/2.757539/2.749128;
adaptive 2.761456 (12.70 reads), stationary 2.749126 versus large
R58 2.687171 and prior local CPU GPT 2.346138. Timings exclude calibration
and use different backends for GPT and SRN. Three guarded jobs passed,
including the 16 × 5 dense fixture, causal and stationary checks.
