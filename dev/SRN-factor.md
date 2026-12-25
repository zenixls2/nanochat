# R60: factorial filtering with a normalized product readout

This is a new SRN branch. Replace the controller/site pair by F independent
transition mechanisms with a **joint** belief. Given shifted input history
h_t (BOS at t=0), sample z_0 from the product of F priors and set

    A(i,j) = product_f A_f(i_f,j_f)
    U(j,v) = product_f B_f(j_f,v)
    D(t,v) = product_r G_r(h_t,v)
    Z(t,j) = sum_v D(t,v) U(j,v)
    p(z,y) = pi(z_0) product_t [D(t,y_t) U(z_t,y_t)/Z(t,z_t)]
                         product_{t>0} A(z_{t-1},z_t).

Use the two base-sqrt(V) digits of the previous token as gate indices.
All potentials are positive. Z couples the sites: multiplying independent
filtered marginals loses correlations at the first informative observation.
For fixed gates, the output affine dimension is at most min(V-1,K^F-1).
The log odds of each component are additive, of dimension at most F(K-1)
across states. Thus joint cardinality alone guarantees no gain. Full affine
rank is possible: set B_f(i,v)=x_v^(i K^f) for distinct positive x_v,
giving a Vandermonde matrix up to row/column scales. This is an existence
proof, with no conditioning or learnability guarantee.

## E-step and M-step

With normalized forward rows a, let p=a_prev A (initially pi),
e=DU/Z evaluated at the observation, c=sum_j p_j e_j, a=p*e/c.
Start b_last=1. Then g_t=e_t*b_t/c_t, b_prev=A g_t, gamma_t=a_t*b_t.
For each f, L is a_prev propagated through axes before f, R is g_t
pulled back through axes after f. Flatten all axes except f into rows.
The edge counts for f are A_f multiplied elementwise by sum L^T R over
times and sequences. This follows by summing the other edges first.
Normalize these counts along destination; normalize initial gamma
marginals for pi_f. Rows with zero exposure keep their previous values.

Hold gamma fixed for the emission M-step. Index every log potential by
m and write phi_m(t,j,v) for its indicator. There are L=F+2 active
features per triple. The objective and its first two derivatives are

    Q = N dot theta - sum_tj gamma_tj log Z_tj
    N_m = sum_tj gamma_tj phi_m(t,j,y_t)
    grad Q = N - M,   M_m = sum_tj gamma_tj E_p[phi_m]
    Hess Q = -sum_tj gamma_tj Cov_p(phi).

Row shifts and token offsets transferred between factors are gauge
freedoms; negative semidefinite curvature gives no unique log coordinates.
No independent normalization of N can account for Z. For increment d,
log x <= x-1 and convexity of exp yield the separable minorizer

    Q(theta+d)-Q(theta) >= sum_m N_m d_m - M_m (exp(L d_m)-1)/L.

The maximizer is log(N/M)/L. Use log((N+eps)/(M+eps))/L instead:
it lies between zero and the maximizer componentwise, including the
zero-count limits. Each term is nonnegative, without treating eps as
a Dirichlet prior. Recenter each potential row after the update. More GIS
steps need freshly recomputed M at fixed gamma. One step is GEM, with
monotonicity only for that same batch in exact arithmetic. For streaming,
blend each stochastic row of A and pi with its normalized MLE and damp
each log increment by eta in (0,1]; concavity preserves the bound.
No full-stream ascent follows. Monitor for underflow; reject nonfinite
or nonpositive weights rather than silently pruning states.

## Engineering

Let n=K^F, m=batch times length. Neither an n by n transition nor an
m by n by V posterior is needed. Factorwise sweeps cost O(m F K n).
Compute the normalizer as D @ U.T and use R=gamma/Z. The two sets of
model moments are reductions of U*(R.T @ D) and D*(R @ U).
The empirical moments use posterior marginals and indexed scatter.
For repeated previous tokens group rows of R by token before these
products; cache Z per distinct history feature. No grouping by target.
Total normalizer work O(unique_history n V), still exponential in F.
Two factors of 16 use 256 joint cells, 33,312 learned scalars for V=1024
before gates, plus 65,536 gates. Four of 16 require 65,536 cells and
256 MiB for U alone. Start with two, measure before scaling. The new
transition omits R58's inner loop and is not a matched R59 comparison.

See [emission alternatives and counterexample](SRN-factor-em.md) and
[cut derivation and storage schedules](SRN-factor-cost.md). The MLX pilot
`nanochat/srn_factor.py` saves forward and reverse cuts for batched edge
GEMMs. Its inference path groups F>2 modes into two contiguous Kronecker
blocks, cached until the next parameter replacement. For block sizes a,b
this costs n(a+b) MACs per message and a²+b² cached scalars. It trades
additional arithmetic for fewer small launches. Replace parameters as
whole arrays when loading a model. Time checkpointing and log-space
fallback in the notes are design options; the pilot uses FP32, a workspace
preflight estimate and rejects updates with extreme product ranges.

## M3 synthetic checks

`python -m scripts.srn_factor_checks` via the guarded `nano_research.py
factor-checks` entry. Both runs passed integrity before measurement.
Path enumeration for F=1..4 with K=2 matched the scaled likelihood,
initial, edge, empirical and model moments. Six updates per toy case
checked same-batch ascent within FP32 tolerance, plus shifted causality,
weight intervention and predictive likelihood after parameter replacement.

| Factors × sites | Dense ms | Grouped ms | E+GEM ms |
|---|---:|---:|---:|
| 2 × 16 | 0.5525 | 0.5876 | 8.9569 |
| 3 × 8 | 0.9014 | 0.4929 | 13.1530 |
| 4 × 4 | 0.3099 | 0.3262 | 11.3895 |

The first two columns time 2,048 independent forward transitions with
cached matrices and compare outputs. The last measures a whole synthetic
32×64 batch on the factorwise training path. Medians of nine after three
warmups, synchronized MLX, one machine. Earlier ungrouped times were
0.4264, 1.0858, 0.8260 ms; dense baselines also varied between runs.
Peak sampled RSS 135.4 MiB, peak MLX 87.65 MiB in the grouped run.
The 3×8 crossover is specific to this benchmark. No real-corpus BPB
or 4×16 throughput has been measured.
