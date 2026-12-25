# R62-B: restoring full future propagation to R61

The gate depends on the last observed **or latent** token h. Before the
next emission keep W[h,z], the probability of last token h and current
joint site z conditional on all evidence so far. Start at (BOS,pi).
For a known previous token store just the corresponding row. Define
G[h,v] by the three frozen gates, U[z,v] by the two emission factors,
Z=G U^T and T=C P by the same rounded R61 restart and compulsory step.

    J[v,z] = U[z,v] * (G^T @ (W/Z))[v,z]
    p(v)   = sum_z J[v,z]
    skip:     W' = J T
    observe v: W'[v,:] = J[v,:] T / p(v), all other rows zero

This sums every history sharing (h,z) because all future kernels are
identical given that pair. Induction gives every finite continuation law
by successive conditioning. The last-token and site marginals alone
generally do not determine this joint. Each skip costs O(V²n+Vn²),
n=K^F, instead of building a (Vn)² operator. Prediction does not require
the unobserved targets. The compulsory time step separates this operation
from increasing R61's *within-token* restart depth.

For optional retrospective queries use the adjoint. Given a likelihood
B[v,z'] for later evidence and a mask m on the current emitted token,

    Bprev = (G @ (m[:,None] * U.T * (B @ T.T))) / Z.

Rescale by a common scalar between steps. Contract the backward message
with the forward joint to smooth any one missing position. Retain the
evidence sequence and the starting state to re-query other positions.
The predictive joint alone cannot reconstruct old trajectories. No top-k,
top-p, beam, TT approximation, or argmax is involved. Exact summation
refers to the frozen finite-state law in real arithmetic; MLX FP32 and
the original R61 restart cutoff still apply.

## Usage and checks

```python
s = net.future(prefix_ids)        # snapshot a loaded Precision model
p64 = s.horizon(64)               # does not consume observations
p_gap = s.smooth([None, 17])      # p(next | prefix, ?, ?, token 17)
s.skip(2).observe(17)             # condition on that same evidence
p_after = s.next()
```

In H22/r22 run `../.venv/bin/python memory_guard.py ../.venv/bin/python
nano_research.py future --prompt "The capital of France is"`; optional
`--save ../H22/r22/forecast.npz` creates a new archive relative to the
nanochat checkout. The R61 checks run first. Tiny full-string enumeration
(4^5) had max absolute error 7.95e-8, including backward smoothing.
With the frozen R61 model, direct enumeration of 1,024² pairs agreed
at horizon two to TV 2.48e-7. The seven readouts from 1 through 64 all
had 1,024 positive entries on this prompt. 63 skips plus readouts took
69.0 ms on one M3 run, excluding setup; the joint alone occupied 1 MiB.
This measures propagation, not long-range accuracy. Training remains R61.
