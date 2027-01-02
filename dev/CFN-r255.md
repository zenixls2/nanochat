# R255–256: step-independent updates and predictive change

R233 seed 107, 785,104 FP32 weights, ordered lookup gradients. Each arm
consumed 4096 training batches and scored the next 128 training batches.
The reference is scheduled, bias-corrected Adam with R250 limits. The
candidate retains the two fixed-size moving moments but uses no step index:

    m' = .9 m + .1 g
    v' = .999 v + .001 g²
    d  = −.0032 m' / (sqrt(v' + m'²) + 1e−8)

Since v' ≥ 0 each absolute coordinate is bounded by .0032 before applying
the same R250 limits. The moments still encode recent gradient history.
The experiment changes damping and scheduling together.

| update | order | suffix NLL | peak absolute step | KL p95 | KL max |
|---|---|---:|---:|---:|---:|
| reference | original | 4.086623 | .01000011 | .018332 | .034322 |
| reference | adjacent swaps | 4.092465 | .01000005 | .022851 | .026616 |
| candidate | original | 4.034138 | .00316268 | .017317 | .050466 |
| candidate | adjacent swaps | 4.045016 | .00316247 | .014453 | .030979 |

Every 64th step we measured mean KL(before || after) on the first four
training sequences. Order-induced absolute NLL difference rose from .005843
to .010878, maximum weight difference rose from 3.266 to 3.748; relative
L2 fell from 1.05895 to 1.05730. Reject under the joint stability rule.

## R256: diagnostic only

Every 16th step along the unmodified original-order candidate trajectory,
estimate half the directional Fisher quadratic on the current batch's first
four inputs using `f = mean ||sqrt(p(+h)) − sqrt(p(−h))||² / (2h²)`
along the proposed update, h=1/8. Halving h changed f by .033% median,
.403% p95. Pearson correlation with actual KL was .986 on those inputs
and .742 on the fixed first four sequences. At each point independently
evaluate `min(1,sqrt(.01/f))` times the update without advancing that branch.
The unchanged trajectory reproduced R255's NLL and original sampling grid.

69/256 hypothetical steps shrank. Fixed-probe KL p95 fell .018001→.008589,
maximum .071286→.010513, and counts above .01 fell 31→4. In the second
half p95 fell .005459→.004429 but the peak remained .008946, already below
the target. This misses the prespecified strict reduction in both halves.
No feedback integration or claim of improved training quality.

Fresh guarded runs `H22/r22/r255.log` and `r256.log` passed; worker peaks
174.3 and 169.0 MiB. Training only, no validation, checkpoint or MATH-500.
