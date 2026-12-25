# R61: a shared-depth recurrent transition

Keep the R60 observation model. Between observed tokens draw a single
N>=1 with probability rho (1-rho)^(N-1), independent of the starting
state, then take N steps of P = tensor product of A_f. This makes one
ordinary time step compulsory and inserts a geometric loop at the same
position. All factors share N. For q=1-rho,

    C = rho (I-qP)^-1,   D = CP = PC,   dD = C (dP) C / rho.

Indeed D = (C-rho I)/q for q>0; the derivative also holds at rho=1.
For a normalized forward row a and backward column g including emission
and inverse scale, a D g = 1. A marked edge of P on any of the N steps
splits the walk into two independent geometric sums. Its expected count
is P_ij (a C)_i (C g)_j / rho. Thus R60's mode-wise cuts need only two
extra actions of C and one count rescaling. The total number of expected
edges per factor is a C P C g / rho, generally **not** 1/rho after
conditioning. Normalize counts by source. Hold rho fixed; if estimated
by ML, rho = number of gaps / expected number of steps (one factor).
The emission and initial-state sufficient statistics are unchanged.

This is the infinite-depth solution of the restart ODE, followed by P.
It has no eigenbasis requirement. For small joint dimension precompute
C by doubling the partial geometric sum: S_1=rho I, H_1=qP;
S_2n=S_n+H_n S_n, H_2n=H_n H_n. Return S_n+H_n, assigning the
omitted tail to step n. Row TV error is <= q^n in exact arithmetic;
normalizing rows corrects roundoff. The infinite-depth count identity
applied to this approximation is approximate EM. A TV bound alone does
not certify posterior error on rare observations. Use FP64 checks on
small problems. Large n-state models should avoid n² tables.

For the ~123K run, use two 16-state factors, two digit gates and a third
previous-token residue gate (24 rows). Total 123,424 scalars, BOS reset
per 64 tokens. GIS uses five active indicators, with online damping.
The precision references and guarded acceleration experiments are
separate from the production update. Freeze architecture before scoring.

## Implementations and checks

* [Spectral and residual derivation](SRN-precision-spectral.md): that
  note counts zero-or-more optional jumps; the training rule above also
  counts the compulsory jump. The FP64 3×4 example had TV 3.89e-16
  versus the dense inverse. Residual stopping at iteration 15 gave
  TV 2.11e-11 (bound 3.23e-11); a defective factor triggered fallback.
  Finite time tau=4 used 21 terms beyond zero at tolerance 1e-9.
* [TT](SRN-precision-tt.md): the dense validation pilot reconstructs,
  clips and renormalizes. At target TV 1e-4, 4×8 nearly rank-two data
  needed 96 of 4096 scalars (TV 1.85e-6); unstructured data needed 8320.
  The full run stores all 256 joint entries. TT is not used for scoring.
* [Fisher and Anderson](SRN-precision-gem.md): fixed tiny posterior,
  12 iterations, Q -42.4271 for GIS vs -40.6180 with 11 accepted
  accelerations. History is invalid after the next E-step. This is
  a small-objective test, not a speed or generalization measurement.
* MLX compiles doubling and elementwise GIS; forward/backward use cached
  dense C and factored P. At rho=.5 five doublings reach n=32,
  q^n=2^-32 before FP32 roundoff. This is a cutoff, not the expected
  path length (two prior steps). The implementation does not provide
  an interval-arithmetic guarantee. The dense cache is capped at 1024
  states. No production TT, Anderson or spectral fast path is assumed.

## R61-K, matched first shard

Guarded `nano_research.py r61climb` runs the controls before scoring;
`precision-checks` and `precision-audit` run standalone checks and frozen
interventions. See [R59](SRN-climb.md) for the identical stream, split
and comparison limits. A first attempt stopped on a range check after
step 1024 (3.298934 BPB there). Restarted from scratch with .001
Dirichlet pseudo-counts for priors and transitions, GIS epsilon .5,
eta=.1(1+step/128)^(-.55). Recenter each log row by its midrange and
clamp the proposal to [-7,7]. With initial spread <=14, each increment
is shortened toward zero and retains the GIS minorizer. This is a
penalized batch update, with no online monotonicity guarantee.

| Targets | R61 BPB | R59 SRN16 | R59 GPT |
|---:|---:|---:|---:|
| 2,097,152 | 3.123043 | 2.934502 | 2.548323 |
| 25,165,824 | 3.050543 | 2.787764 | 2.286729 |
| 99,117,056 | 3.089545 | 2.770771 | 2.207066 |

48,397 updates, 395.50 s excluding validation and I/O, MLX peak 43.66 MiB,
sampled worker RSS 512.2 MiB. Both data and BPE digests matched R59.
Final NPZ SHA256 `81f91385714cda22510063d57a18c49e73118efa2d05b5cedfbcf84ff32ab39f`.
Weight, causality, dense numerical derivative (including repeat visits),
replay and integrity checks passed. Validation was observed during
development, with one seed and exact-document de-duplication only.

Frozen diagnostics: rho=1 (one compulsory transition) 3.089380;
replacing every transition row with its initial prior 3.091038;
flattening emission factor 0/1/both 5.977678/6.081303/9.391504;
flattening gates 5.275368. The tiny transition effect contrasts with
large emission perturbations. Gauge freedom means these do not assign
unique credit to individual factors. A reset retains prior-token gates.
These are interventions on the final checkpoint, not refitted baselines.
