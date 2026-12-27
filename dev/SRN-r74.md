# R74: separate transport depth from refresh depth

For a causal input prefix let \(P_l\) be the R73 transition computed from
the previous site vectors. For any split, \(P_{1:D}=P_{1:j}P_{j+1:D}\)
in this order. Once formed, these maps can be reduced as a tree. Formation
itself is sequential across layers. Tree products do more arithmetic than
applying each matrix to one vector, so time the backward pass as well.

At each position, freeze the kernel on the first layer l >= 2 whose
maximum row TV from its predecessor falls below a preset threshold.
Then apply \(P_{1:l-1} P_l^{D-l+1}\). This preserves all mass under the
modified model. For the original, telescoping bounds endpoint TV by the
sum of actual subsequent differences from the frozen kernel. The last
observed change alone does not certify that bound. Decisions may only
depend on that prefix. The diagnostic keeps computing reference layers
for other positions, including the prefix contributions at those layers.

For training, separately test a fixed refresh cap of two, using the same
sampled D, Adam and initial weights. Binary powers allow gradients through
all uses of the final shared kernel. This changes the architecture for
D>2; compare against both the full gradients at D<=2 and an explicit
repeated-kernel oracle for D>2. Compare paired cold and warm throughput
and score the frozen original checkpoint before considering longer runs.

## Results on M3

See [rank identities](SRN-r74-rank.md) and [outer scan proposal](SRN-r74-scan.md).
`scripts/srn_refresh.py` uses the pinned R73 Fast final model for `r74rank`.
On the first 32 shifted validation sequences, pool over positions and sites
where applicable, center each column and use entropy rank of covariance
eigenvalues. These are activation statistics, including base token/site
variation, not Jacobian ranks. h is after the update; Q/K/V feed that update.

| Round | h (32) | Q (4) | K (4) | V (16) |
|---|---:|---:|---:|---:|
| 1 | 1.110 | 2.845 | 3.577 | 12.592 |
| 4 | 1.030 | 2.846 | 3.601 | 10.621 |
| 8 | 1.021 | 2.846 | 3.605 | 10.629 |
| 16 | 1.018 | 2.846 | 3.606 | 10.643 |

One component covers 99% of h variance from the fourth sampled round
onward. The read transition still has rank 16. No coordinates were removed.

| TV threshold | Mean refresh depth | BPB | Torch scoring seconds |
|---|---:|---:|---:|
| disabled | 16 | 2.61983350 | 9.83 |
| .0001 | 12.05 | 2.61983448 | 10.00 |
| .001 | 5.57 | 2.61985565 | 7.79 |
| 1 (always freeze at 2) | 2 | 2.61980082 | 2.24 |

All 103,680 held-out targets, 262,007 bytes. A batch exits dynamic updates
only once all positions stop; mean depth is not compute time. These are
teacher-forced timings, not autoregressive decoding rates.

`r74bench`: four fresh 320-update ClimbMix arms in table order. Same seed,
inputs and depth draws. Warm rate includes packing and Adam over steps
65–320. Total time includes building depth graphs. BPB here always uses
the original 16-refresh evaluator, including for the cap-trained arm.

| BP arm | Warm targets/s | Total s | MLX peak MiB | BPB |
|---|---:|---:|---:|---:|
| R73 Fast | 72,659 | 9.39 | 534.8 | 3.291120 |
| Balanced ordered reduction | 66,683 | 10.67 | 575.2 | 3.291120 |
| Diagonal plus rank four | 64,258 | 19.45 | 531.9 | 3.291120 |
| Two refreshes + binary powers | 118,953 | 5.54 | 149.4 | 3.287522 |

The tree reduces only the final ordered product. Both exact alternatives
were slower. The two-refresh model changes later kernels and reached 1.64×
warm throughput. Tests compared losses and gradients at depths 0/2/7/16,
including against explicit repeated kernels, plus causal suffix intervention,
checkpoint and split checks. This is a single paired pilot. `r74full` trains
from scratch and evaluates with `Refresh(32)` and `reset(1.)`, retaining
all 16 validation transport steps. Use `r73fast` to retain dynamic refreshes.

## Full training result

ClimbMix shard 00000, same fresh initialization (3.983458 BPB), 48,397
updates, 99,117,056 targets, identical depth draws. Accumulated training
time includes compilation, excludes validation and data preparation.

| Run | Seconds | Targets/s | Sampled process RSS MiB | Held-out BPB |
|---|---:|---:|---:|---:|
| R73 Fast | 1315.36 | 75.35k | 576.1 | 2.61983350 |
| R74 two refreshes | 579.04 | 171.17k | 503.1 | 2.62290414 |

2.27× throughput with a +0.003071 BPB regression. Unlike the frozen
intervention above, this changes the gradients and the learned weights.
Best and final checkpoint replay passed, with identical hashes for R74.
These are separate single runs. The short MLX allocation peak reduction
does not carry over proportionally to the full process RSS.
