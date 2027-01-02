# CFN: local adjoints and sensitivity to batch order

## R252 — moving-frame Metal VJP

For each channel write `T = r R(-angle) Sprev`, `S = T + (k v,0)`,
`E = r² Eprev + k²`, where `r = exp(-k⁴/2)`. With state and energy
adjoints `P,D` including the current read, the local angle derivative is
`P·(Ty,-Tx)`. The write derivative before sigmoid is
`Px v + 2k D - 2k³(P·T + 2D r² Eprev)` per value lane, then summed.
The kernel recomputes eight segment endpoints per sequence, inverts within
each segment and discards all of them after the VJP. No optimizer history
is added. Forward uses the existing fused prefix; this is a first-order
FP32 implementation of the mathematical recurrence.

The first precheck caught a name collision with the local decoder. After
aliasing the import, the fresh guarded run passed shifted CE, future cuts,
read intervention and all 31 parameter gradients against the scan. At
write-logit shifts 0 and ±6, maximum source/clock gradient errors were
1.17e-6/3.34e-6. Both arms used ordered lookups, 64 warmup steps and
32 alternating paired blocks of 16 full Adam steps. Median step time
14.749 → 16.666 ms, paired speed ratio 0.8835 (bootstrap 95% 0.8807–0.8892),
0/32 wins. Keep the original training backend. Log: `r252.retry.log`.

## R253 — independent starts for the R250 update bound

R233, 785,104 FP32 weights, ordered lookup, 4,096 updates, followed by
128 untouched batches of the training stream. Swap adjacent whole batches
only during updates. Clamp each Adam delta to ±0.01 and then bound its L2
norm at 1% of the current parameter norm. Moments retain fixed size;
the schedule and bias corrections still depend on the step. No state
persists between arms. The short runs use the same training data.

| seed | bound | original / swapped NLL | absolute gap | relative L2 | max weight gap |
|---|---|---|---:|---:|---:|
|202|off|4.087920 / 4.109641|.021721|1.069495|3.140247|
|202|on|4.086980 / 4.095348|.008368|1.060430|2.755387|
|303|off|4.093491 / 4.078318|.015172|1.076972|3.952422|
|303|on|4.085370 / 4.075150|.010220|1.068793|3.315825|

Both additional starts passed the five non-increase criteria recorded on
the board. Peak absolute step ≤0.01000011 and peak relative step ≤0.01
as printed. This bounds one step only. The two final vectors still differ
substantially, and [seed 107](CFN-r250.md) had a larger maximum weight gap
under clipping. Keep as a full-run candidate. Guarded `r253.log` passed,
worker peak sampled RSS 197.9 MiB. Neither experiment scored validation,
used MATH-500 or exported weights. No BPB improvement claimed.
