# R31–32: keeping both SRN layers useful

Design proposal. R31 should establish whether the controller changes site
predictions under a fixed update rate. R32 can then test whether learning
when to update improves held-out bits per byte (BPB). Keep the emission,
data order, training budget and state sizes matched across this comparison.

## A source-dependent clock

Use the joint filter over controller `k` and site `i` from `SRN.md`.
Factor the transition, retaining correlations in the filter. For source
`a=(k,i)` and destination `b=(l,j)`:

    A[a,b] = T[k,i,j] S[j,k,l]
    q[t,a] = sum_h w[h] sum_r U[x_{t-lag[h]},r] G[r,a]
    P_t[a,b] = (1-q[t,a]) 1[a=b] + q[t,a] A[a,b]

Here `G` is the probability of **running** both factors. Holding copies
both indices. This convention assumes simplex token embeddings U shared
across lags and simplex lag weights w (fixed uniform is a useful control).
For lag-specific gates substitute `G[h,r,a]` and retain h in their counts.
Lag zero reads the token just emitted; use BOS for missing history and
skip the transition after the last target. Unlike `SRN-transition.md`,
the context cannot directly write a destination. Weight sources before
applying A: `f_next_prior = f*(1-q) + (f*q) A`, with `*` elementwise.

## Exact branch counts

For filtered row `f` and column `g = emission_next * beta_next / scale_next`,
compute `d=A g` by contracting S then T. Suppress time indices below:

    beta[a] = (1-q[a]) g[a] + q[a] d[a]
    run[a,b] = f[a] q[a] A[a,b] g[b]
    m[h,r,a] = w[h] U[x_{t-lag[h]},r] f[a]
    yes[h,r,a] = m[h,r,a] G[r,a] d[a]
    no[h,r,a]  = m[h,r,a] (1-G[r,a]) g[a]

Sum run over l for T and over i for S. Sum yes and no separately over
h for G. Scatter their **sum** by lag token and coordinate for U and
by lag for learned w. Accumulate across valid steps under one frozen
parameter snapshot. The coordinate and lag were drawn even on holds.
For each source, summed yes equals its run row sum; summed yes plus no
equals `f[a] beta[a]`, totaling one over sources. A recurrent self-loop
contributes to yes. Counting every unchanged pair as a hold biases the
clock toward freezing. Contract over sources before scattering U counts;
avoid storing a time-by-lag-by-coordinate-by-state tensor.

## Prior and initialization

Use independent row priors `Dirichlet(1 + tau p)` for T, S, U, pi and
other free categorical rows, with positive normalized base p. Use
`Beta(1 + lambda rho, 1 + lambda (1-rho))` for each G entry. The MAP
updates follow by adding log prior to expected complete log likelihood:

    theta_i = (N_i + tau p_i) / (sum N + tau)
    G = (N_yes + lambda rho) / (N_yes + N_no + lambda)

Choose `0 < rho < 1` as the R31 fixed run rate. `lambda` is the number
of expected opportunities at which data and prior have equal weight.
Set strengths per row in the same units as accumulated counts; averaging
counts across batches changes the effective prior. Record strengths and
the fraction of rows with fewer opportunities than their prior strength.
These are prior modes; dropping the ones changes the MAP objective.

Start T with distinct, mildly perturbed rows across controllers and U
and G with independent small perturbations. Identical coordinate gates
give U no likelihood signal initially. For a slower controller, center
S on `p_l = s 1[l=k] + (1-s)/K`, `0 <= s < 1`, and compare against
`s=0`. Use a diffuse T base: the clock already provides persistence.
Conditional on a run from the prior centers the controller switches
with probability `(1-s)(1-1/K)`; multiply by rho for the per-token rate.
Strong stickiness together with rare runs can leave whole rows untrained.
Positive priors keep rows reachable but cannot force specialization.
Heavy uniform smoothing can itself erase differences. Only exact batch
MAP EM with fixed priors and exact updates throughout guarantees
nondecreasing log posterior; online counts or gate clipping lose that guarantee.

## Diagnose collapse before adding capacity

Report multiple seeds and separate training posterior summaries from
causal held-out predictions. Exclude padding and report BOS fallback
frequency by lag. Use natural logs for entropy.

| Question | Measurement and interpretation |
|---|---|
| Are states occupied? | From mean smoothed occupancy report `exp(H)` for controller, site and joint state. Compare pooled entropy with mean per-token posterior entropy. A uniform posterior at every token gives full occupancy with zero token-specific information. |
| Does k matter given i? | Within each site compare controller-specific next-site rows `(1-q) e_i + q T[k,i,:]` at the same history using filtered controller weights and weighted Jensen–Shannon divergence. Also compare T alone to separate clock effects. Check divergence after projection through the shared site emission at fixed context; distinct sites may emit identically. |
| Is the clock identifiable? | Report occupancy-weighted q quantiles, posterior run rate, actual site and controller switch rates, and run mass on the joint diagonal. The observable departure probability is `q[a](1-A[a,a])`; many runs can coexist with nearly frozen states. |
| Does context affect timing? | Measure within-source variance of q over histories and the change in q when replacing one lag's U row with its training-frequency mean. Different U rows can project to identical gates. Rarely occupied sources should not dominate the summary. |
| Does memory help prediction? | Replay prefixes with q fixed to its training mean per source, then separately replace the filtered controller conditional on each site by its training average while preserving site mass. Report paired BPB changes against intact replay. Compare with a retrained one-controller baseline. |

For remote-history tests keep the suffix longer than the largest direct
lag and any finite emission window, perturb only earlier inputs, and
score the same final targets. Report sample size and uncertainty by
document. Replay interventions can induce unfamiliar states; a loss
increase shows sensitivity, while matched retraining tests whether the
extra layer earns its cost. Select priors on validation only. Treat
balanced occupancy without predictive gains as inconclusive.
