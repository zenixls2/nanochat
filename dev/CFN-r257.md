# R257–258: Fisher transfer and feedback

R233 seed 107, R255 autonomous optimizer, 4096 updates × 32 × 64.
Score the next 128 training batches. The current batch's first four
inputs supply the symmetric square-root probability difference at ±1/8
of the proposed update. With half the directional Fisher quadratic `f`,
scale the update by `min(1,sqrt(.01/max(f,1e-20)))`. The moment updates
are unchanged. The controller has no step index or archive of states.

Every 16 steps observe 8 groups of 4 training sequences (columns 5–8 of
the first eight batches). These have already been consumed. They are
distinct from the current estimator positions and never set the scale.
The 2048 group means of KL(before || after) share steps and reuse texts;
they are not independent observations or held-out performance.

## R257: hypothetical steps

Reproduced R255 suffix NLL and 69/256 R256 triggers. Correlations with
group KL ranged .716–.756. All eight p95s decreased. Pooled p95 fell
.020577→.008927, exceedances 262→46. Mean excess over .01 fell in both
halves (.003075→.0000336, .00000369→.00000280), passing the screen.
FP64 checks at samples 1, 128 and 256 verified the grouped GPU KL.

## R258: apply every step

| order | feedback | NLL | shrunk | KL median | p95 | max | >.01 | seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| original | off | 4.034138 | 0 | .003233 | .020577 | .084415 | 262 | 69.23 |
| adjacent swaps | off | 4.045016 | 0 | .003129 | .018721 | .067137 | 258 | 69.41 |
| original | on | 4.004844 | 1865 | .003838 | .010010 | .015513 | 105 | 95.17 |
| adjacent swaps | on | 4.022293 | 1457 | .003689 | .009947 | .045775 | 97 | 91.20 |

Both NLLs improved and exceedances more than halved, while median KL
increased. The maximum absolute weight difference between orders fell
3.748→3.147 and relative L2 fell 1.0573→1.0272. The absolute NLL gap
rose .010878→.017449. This fails the predeclared joint criterion; do
not promote. Timings include diagnostics and compilation. Different
trigger counts alone cannot establish differences in cumulative step size.

Fresh one-worker guarded runs passed (`H22/r22/r257.log`, `r258.log`;
sampled worker peaks 203.1 and 198.4 MiB). No validation, MATH-500,
teacher, checkpoint export or official BPB. See `scripts/cfn_transfer.py`.
