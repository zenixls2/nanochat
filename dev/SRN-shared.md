# R67: shared relation, private coordinates

Write a row state as (c,u,v), c in C, u,v in P, C P²=256.
The same c is used by transition and emission. There is only one draw of
d, shared by the two private updates:

    T[c,u,v,d,i,j] = K[c,d] A[d,u,i] B[d,v,j].
    E[y|h,c,u,v] ∝ G[h,y] L[c,y] R[u*P+v,y].

R is a joint table, so its log odds may have nonzero u,v mixed difference.
G uses the three previous-token addresses of R61. For C=16 there are
32 emission rows, 88 gate rows, 256 initial weights and 768 transition
weights. Sharing is structural; no extra independent storage is obtained.
This tests the destination-conditioned restriction of the full c,d model.

For the scaled HMM forward/backward use the compiled 256×256 matrix.
Sum the edge posterior over time and batch using a single GEMM. Marginalize
this six-index sum onto (c,d), (d,u,i), (d,v,j) and row-normalize. For
emission GIS, sum both observed posterior counts and model exposures over
the appropriate coordinates before taking a log ratio; divide by five
active features (two site rows and three gates). Same damping and spread
limit as R61. Online updates have no global ascent guarantee.

Controls: independent T=K⊗J (J is P²×P²), dense 256×256 T, and
destination-conditioned sharing with C=4/16/64. At C=16 all models
use identical initial emission, initial belief and gates. The controls
vary transition capacity. No geometric restart. Test a split private
readout L[c] R1[u] R2[v] separately, dividing GIS by six. Parameter
matching applies only to the main C=16 vs independent contrast, not
the entire sweep. Prespecify C=16 joint readout for full-shard training.

If D maps a state to c, TD=DK. A private pair contrast with zero c
projection therefore **cannot** write itself into c in an unobserved
rollout. An observation can change that projection through the emission.
Measure private pair survival separately from c survival and from
variation in actual predicted tokens. Keep the full joint throughout.

## After the small screen: explicit write channel

Add an exploratory third arm before full training. Use a latent Bernoulli
route per source c with probabilities w[c,0:2]. Replace K by

    F[c,u,v,d] = w[c,0] K[c,d] + w[c,1] J[u,v,d].

Multiply the expected edge mass summed over i,j by each summand divided
by F. Marginalize route 0 to (c,d), route 1 to (u,v,d), and both to
(c,route), then normalize each table as above. A private swap can now
reach d in one step. The c projection is generally no longer closed;
discarding private coordinates is unsafe. Initialize write probability
at 1/4; learn it from observations. This adds 288 scalars.

## Screen (single seed, 2,097,152 positions each)

ClimbMix shard 0, R59 BPE, validation shard 6542, 262,007 bytes.
Each condition trained from scratch and replayed from saved weights.

| Transition / readout | C | parameters | BPB |
|---|---:|---:|---:|
| shared / joint private | 16 | 123904 | 3.120289 |
| independent K and J / joint private | 16 | 123648 | 3.117897 |
| dense / joint private | 16 | 188672 | 3.122250 |
| shared / joint private | 4 | 160528 | 3.115597 |
| shared / joint private | 64 | 164608 | 3.117377 |
| shared / split private | 16 | 115712 | 3.122030 |
| shared, A=B / joint private | 16 | 123648 | 3.120347 |

Tying combines counts before normalization. The split readout additionally
floors learned rows at exp(-12) to bound six-factor FP32 products. This
screen varies capacity and several small differences are below what one
seed can resolve. Shared16 vs independent16 after eight unobserved steps:
mean private swap TV 2.76e-11 vs 2.66e-5, mean adjacent common-state TV
2.35e-5 vs 1.04e-5. Use private labels 0,1 at each fixed c and average;
compare adjacent c with uniform private distribution. Token diagnostics
project through the BOS emission at the end, not a linguistic task.

See [EM derivation](SRN-shared-em.md) and [equivalence](SRN-shared-equivalence.md).
The compiled filter uses the same full shifted-token × state prediction
as R62 for gaps, with an identity restart. Checks compare two-token edge
posterior to explicit enumeration, private M-step to FP64 counts, and
one missing token to an all-token FP64 sum; no pruning or calculator.

## Full first shard, 48,397 updates per arm

Same 99,117,056 training positions per arm. Final checkpoint, one seed.
Time includes interim evaluations. The sampled worker peak was 513 MiB.

| model | scalars | BPB | seconds | private TV @8 | projected token TV @8 |
|---|---:|---:|---:|---:|---:|
| shared | 123904 | 3.063341 | 284.8 | 4.61e-12 | 1.72e-12 |
| independent | 123648 | 3.070287 | 301.1 | 4.64e-4 | 1.27e-4 |
| write | 124192 | 3.082451 | 351.9 | 1.46e-4 | 6.88e-5 |

The write path transfers the private contrast to c (TV .04050 at step
one, .0001153 at eight, 1.27e-7 at sixteen). It does not improve BPB.
The early common-coordinate advantage also reverses: at step eight
shared/independent common TV is .000398/.002262. The best R67 language
score has the weakest private retention. These artificial interventions
measure transport, not whether the preserved signal helps predict text.
The previous R59 SRN still scores better (2.770771). Source and BPE
hashes matched, all three edge/causality/future checks passed, and all
final evaluations replayed from the saved weights.
