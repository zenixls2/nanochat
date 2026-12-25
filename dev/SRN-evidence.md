# R65: separate observed evidence from the evolving belief

Fix an observed prefix of length L=16 per 64-token row. Score its tokens
with the base R64 filter, no lookahead. At the boundary store the first
L adjacent pairs (a_j,b_j), beginning with BOS. Subsequent tokens may
read these pairs indefinitely but never append to them. The memory block
of the augmented state Jacobian is [0 I]. This does not lower-bound the
sensitivity of the output to that block.

For channel c=1..11 let positive K[a,c], V[b,c] be continuous learned
coordinates. Store M[c,v]=sum_{j:b_j=v} K[a_j,c] V[b_j,c]. Normalize each
row to D. The pair multiset is sufficient; storage can use the original
16 positions with their learned weights, independent of rollout depth.
Positions with the same value add, no retrieval cutoff. A categorical
query Q[h,:] (last observed or hypothesized symbol h) mixes the base
and memory emissions for every latent site:

    E'[h,s,v] = Q[h,0] E[h,s,v] + sum_c Q[h,c] D[c,v].

R64 working-state routing T_v is retained. The read changes the posterior
and thus the next working state. It is not a new query inside T_v.
On the common fixed tape the complete joint W[h,s] propagates linearly:

    J[v,s] = sum_h W[h,s] E'[h,s,v], W'[v,:] = J[v,:] T_v.

This adds only D.T @ (Q[:,1:].T @ W) to the base contraction after
scaling W by Q[:,0]. No [vocab,vocab,site] tensor. Unknown prefix writes
would invalidate this formula. The forecast API requires a complete
observed prefix. After position L even observed tokens only filter W.

For the E-step use E' in the full forward/backward pass. At each suffix
position split smoothed site occupancy gamma_s into base responsibility
gamma_s Q0 E_s / E'_s and memory responsibility summed over s. Distribute
memory credit per c,j in proportion to Q_c D_{cj} 1[b_j=target].
Before L all occupancy goes to base. Update Q from normalized counts.
For channel c in a row, let n_j be the accumulated position credit,
m_j = D_{cj} sum_i n_i. Scatter n,m to K by a_j and to V by b_j.
Their log gradients are N-M. A simultaneous GIS step uses half the
log count ratio since two features fire. Base gates and B use only
base occupancy and three features. Online damping, pseudocounts and
clipping mean no global monotonicity claim. This is the product-weight
variant of the companion retrieval note.

Remove the redundant third gate (h mod 32 duplicates the second gate).
Base emissions 81920, R64 transition/initial 5504, evidence tables
1024*(12+11+11)=34816, total 122240. Retain R64 full-shard schedule.
Evaluate teacher-forced BPB, the seven R62 forecast offsets, disabling
evidence, and cyclically rotating the tape values while retaining keys.
Keep original weights intact. Fixed held-out validation, single seed.

## R65 results and update diagnosis

See [closure](SRN-r65-closure.md) and [retrieval EM](SRN-r65-em.md).
`nano_research.py r65climb` trained 99,117,056 targets from scratch
(48,397 updates, 191.75 s update time, MLX peak 37.07 MiB, RSS 535.1 MiB).
First result: disabling the read improved BPB. For an absent query h,
the online row proposal `norm(counts+.001)` implies **11/12 read mass**
even with no evidence. Repeated convex blends pull rare rows toward
this prior. The original checkpoint is retained for reproducibility.

Post-hoc `nano_research.py r65cal` keeps relative channel odds fixed.
Only the binary read probability changes. On 16,384 random disjoint
64-token training rows (seed 65), aggregate each sweep's counts before
normalizing. Replace the probability by `(read+.01)/(total+.10)` on
observed rows; leave unobserved rows alone. Six sweeps, training log
likelihood -5,857,806.5 to -5,704,768.5 before the last update. This
fixes multiple aspects of the update together, so the experiment does
not uniquely identify the prior as the cause.

| Frozen intervention | Mean read | BPB | 7-offset bits | offset 64 |
|---|---:|---:|---:|---:|
| original | .24503 | 3.191357 | 9.144590 | 9.401793 |
| calibrated | .03978 | 3.107541 | 8.838801 | 9.095797 |
| calibrated, rotated values | .03978 | 3.108079 | 8.848969 | 9.129721 |
| read disabled | 0 | 3.118700 | 8.864833 | 9.141679 |

Calibrated gains over disabled reads exceed those over rotated values:
many benefits could come from knowing the prefix token multiset. This
does not demonstrate long-range binding. R61 still wins overall (3.089545
BPB and 8.826859 bits). Reused 262,007-byte validation and 130 anchors.
Both guarded runs passed weights-only preflight, split and token digests,
R64 regression, 256 continuation paths, causal, smoothing, interventions,
reload and finite differences for all 10 blocks (max error 5.81e-4).
To reconstruct, load all FIELDS from `r65climb/latest.npz` (SHA256
`0a836069610451730096d867fd2d1d5bce5a38cf1b7c68808a285922ac31e245`),
check the `parent` field of `r65cal/route.npz`, then replace only `route`.
