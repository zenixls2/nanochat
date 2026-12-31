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
