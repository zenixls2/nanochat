# R69: what can one evidence mass per row preserve?

Theory for [R68G](SRN-geometric.md), not a change to that run. The
distinctions below are between a frozen E-step objective, its surrogate,
and the actual observed-data likelihood. No teacher or test labels enter.

## 1. Augmentation determines which rows are categorical

Condition on observed shifted prefixes. Include in the latent variables
every geometric step, proposal (including failures), residual/read choice,
route, chosen occurrence and destination site. For a read from site i at
time t, the proposal probability through route r and occurrence j is

    alpha Q[i,r] K[r,a_j] V[b_j,l] / sum_{s<=t} K[r,a_s].

Here b_j is the shifted input and a_j its predecessor. Acceptance is
s[b_t,l]. With strictly positive acceptance, summing zero or more
rejected proposals gives exactly the normalized accepted kernel. For
expected accepted departures m_i, proposal G and Z_i=sum_l G_il s_l,
the extra failed counts are m_i G_il (1-s_l)/Z_i. Include both kinds
in route/position/value statistics. This removes the acceptance
normalizer from the complete log likelihood. It does **not** remove
the prefix key normalizer.

With separate parameters, pi,T,S, shared/write routes, Q and V now have
categorical blocks, and acceptance has Bernoulli blocks. For an interior
row exactly fitted to frozen counts h, store p=h/sum(h) and c=sum(h).
With a new count vector n the exact discounted update is

    c' = lambda c + sum(n),   p' = (lambda c p + n)/c'.

If c'=0 keep p. A fixed prior a already included in c p requires adding
(1-lambda)a to numerator and its mass to denominator. This identity
does not reconstruct old counts from arbitrarily damped weights or
clipped probabilities. Pool tied rows before normalizing. Recomputing
old posteriors at new weights is a different E-step.

## 2. One conditional family for emission and key

For each frozen case x with exposure w_x and possible output y, let

    p_theta(y|x) = b_xy exp(sum_g f_xg theta_gy) / Z_x(theta),
    sum_g f_xg = L,  f_xg >= 0.

Emission: x=(final site, shifted token, trace), b=1 and L=4: one site,
two token digits, and trace coefficients (1-r,r). Key: fix route r,
y is a predecessor type, b_xy its multiplicity in the available prefix,
f=1, L=1. Ignore zero-support outputs. Remember the posterior count
of choosing the key, not the count of observing that token in text.
For emission use final-site credit, not geometric occupancy.

    F(theta) = <N,theta> - sum_x w_x log Z_x(theta) + constant
    M_gy = sum_x w_x f_xg p_theta(y|x)
    gradient F = N-M
    -Hessian F = sum_x w_x (f_x f_x^T) tensor Cov(p_theta(.|x)).

Cov(p)=diag(p)-pp^T. Thus each block is concave in log coordinates,
with row-shift gauges and possibly more null directions. Fix gauges or
work on the quotient before interpreting curvature. Even a diagonal
gate has interactions via the normalizer. See [emission](SRN-r69-gis.md)
and [keys](SRN-r69-keys.md).

**Exact compression test.** At a common reference theta0 and displacement
d, the historical objective changes by

    <N-M0,d> - sum_x w_x KL(p0(.|x) || p_new(.|x)).

This follows by expanding log p_new - log p0. If theta0 was an exact
unconstrained optimum, the first term vanishes. Otherwise keep it,
including regularizer terms if present. Equal optima and row masses
need not imply equal KL functions. Exact replay of this frozen objective
can store N and aggregated exposures keyed by identical f and proportional
base measures b, or replay those cases from disk. N itself is recoverable
from M0 at an exact unregularized interior optimum. Never use old M at
new theta as if it were the new normalizer derivative.

**Counterexamples.** Binary emission with log odds a_i+b_j: compare
equally weighted (1,1),(2,2) against (1,2),(2,1), outcomes balanced in
every case. At zero logits all margins, N, M and weights agree. Set
a=b=(t,-t). The historical loss increase per unit mass is log cosh(t)
for the first and zero for the second. For key, compare two singleton
supports {a},{b} with two equal supports {a,b} each used half on a
and half on b. At equal keys N=M=(1,1) for both. The first probability
law is invariant to a log-key change, the second is not. Thus even the
old first moments need not identify the historical objective.

## 3. A conservative row-only alternative

Let C_g=sum_x w_x f_xg. Hoeffding's lemma and weighted Cauchy give,
for **any** old data with those row masses,

    sum_x w_x KL(p0 || p_new)
      <= (1/8) sum_x w_x range_y(sum_g f_xg d_gy)^2
      <= (L/8) sum_g C_g range_y(d_gy)^2
      <= (L/4) sum_g C_g ||d_g||_2^2.

Use the whole vocabulary for the range if support is unknown. Last
inequality uses (max-min)^2 <= 2 sum d_y^2. This is a bound on
distribution change, not a guarantee of remembering facts. Centering
rows tightens the last bound. At an old optimum this bounds frozen
historical loss. With a known residual norm R_g add sum R_g ||d_g||;
without stationarity the KL bound still holds but loss can be first
order. One always-valid, looser loss bound is sum C_g range(d_g),
since each log partition increment lies between min and max shift.

For a new batch obtain a GIS lower bound using log u <= u-1 followed
by Jensen's inequality for exp with weights f/L:

    F_new(theta+d)-F_new(theta)
      >= sum_gy [N_gy d_gy - M_gy expm1(L d_gy)/L].

Adding the same epsilon to N and M weakens this bound and keeps it
tangent at zero. For eta in (0,1], lambda>=0 define a penalized update
by maximizing this bound minus lambda L/4 sum C_g ||d_g||². Include
an optional ridge mu/2 sum ||d||². Each scalar optimum solves

    a - b exp(L d) - h d = 0,
    a=N+epsilon, b=M+epsilon, h=lambda L C_g/2 + mu.

The left side is strictly decreasing. Its root lies between zero and
log(a/b)/L; bisection or safeguarded Newton suffices. At h=0 this is
ordinary smoothed GIS. A step eta times the root (or clipped toward
zero to respect a feasible log box) has nonnegative penalized lower
bound by concavity. At a stationary historical reference this also
certifies improvement or equality for new + lambda old frozen objectives.
For a nonstationary reference this guarantee applies to the penalized
new objective only. With the exact old score, add lambda(N_old-M_old)
to a and bracket afresh when h>0. A more conservative certificate
for arbitrary old scores subtracts lambda sum C_g range(d_g) instead;
it can freeze learning. A finite numerical solver should verify the
bound and use d=0 on failure.

One scalar per row stores C_g, updated as lambda C_g + current exposure.
This is **not** the R59 moving average of full sufficient statistics.
Set lambda=1 for cumulative mass; permanent accumulation can suppress
late learning. For the current 16-site, 66-gate, 4-route design, 86
FP32 masses use 344 bytes vs 352,256 bytes for one 86×1024 table.
This excludes model weights, batch scratch, categorical counts and
replay. FP32 cumulative small increments may stall; use FP64 for masses.

## 4. A middle ground that keeps a functional surrogate

At batch s, anchor the GIS minorizer at theta_s. Dropping constants
it is sum [N_s theta - M_s exp(-L theta_s) exp(L theta)/L]. Therefore
the discounted sum of these **bounds** is encoded by

    A <- lambda A + N_s,   B <- lambda B + M_s exp(-L theta_s).

In a fixed gauge with positive entries the free optimum is
theta*=log(A/B)/L. Storing the exact unconstrained optimizer plus
one positive scalar **per cell** B recovers A=B exp(L theta*).
With damping, clipping, gauge changes or approximate optimization keep
both arrays or explicit scale/residual metadata. Use logaddexp for
large dynamic range. This preserves old minorizers, not the original
historical objective: stale bounds are not tangent at the new reference.
This is an optional theory control, not an instruction to reinstate EMA.

## 5. Recursive quadratic memory: exactly one mass per row

There is a stronger use of the KL bound. Change the stored functional,
not the features. At insertion s, freeze responsibilities and the anchor
u_s. Set g_s=N_s-M_s(u_s) and h_sg=L C_sg/2. For each block,

    F_s(u) >= F_s(u_s) + sum_g [g_sg · (u_g-u_sg)
                               - h_sg ||u_g-u_sg||² / 2].

This global tangent minorizer follows directly from section 3. Use
row-mean-zero logits, without changing the block gauge between insertions.
The discounted sum of all these quadratics is exactly, up to a constant,

    -sum_g H_g ||u_g-m_g||² / 2.

If the live weights represent its unconstrained maximizer m, take u_s=m.
Completing squares gives an online algorithm with no per-cell optimizer
state:

    H'_g = lambda H_g + h_sg
    m'_g = m_g + g_sg / H'_g.

Keep m unchanged for zero denominator. A positive initial H is a ridge
around the initial weights, discounted along with history. In exact
arithmetic sum_y g_sgy=0 keeps logits centered. Recover coordinates
from normalized weights by row-centering their logs. In likelihood-ratio
form multiply each weight by exp((N-M)/H') before normalizing. For
L=4 and L=1 the new curvatures are respectively 2C and C/2. Since each
of N,M has row sum C the per-step magnitude is at most 2/L when C>0.
Computing C only requires a reduction of the batch counts. The gain over
the incoming anchor on the combined quadratic is sum ||g_sg||²/(2H'_g)
for positive denominators, and the current frozen F_s cannot decrease.
The old **actual** F_s may differ from its stored lower bound.

Damping by eta in (0,1] can be made exact for a more conservative
quadratic by adding curvature (1/eta-1)H'_g at the current anchor and
storing H'_g/eta. Repeated small eta can inflate this mass exponentially;
do not mechanically reuse R68G's schedule. A better bounded increment
uses h_sg + tau_sg, tau_sg>=0, in H'_g. For example choose the minimum
extra curvature making max|g_sgy|/H'_g <= a chosen step radius. This
limits step size but does not enforce an absolute log box.
Active hard clipping breaks reconstruction of m from the constrained
weights. Either retain the unconstrained center separately or explicitly
change the surrogate by adding a linear correction and account for loss
of tangency. Do not claim exact accumulation after silent clipping.

The recursive update is a scalar-curvature online MM alternative to
GIS, **not** an algebraic shortcut for the original GIS trajectory. Its
worst-case curvature may severely under-update rare tokens in a large
vocabulary. A fixed positive diagonal metric D_g with D_g >= I can
replace I throughout (use D_g^-1 g_sg, D-weighted row centering); a
changing per-cell metric generally requires additional state. Repeated
insertion of older data would require subtracting their old surrogates
to avoid double counting.

## 6. Finite geometric law and exact credit

For a future implementation matching the forward polynomial exactly,
start S=.5I,H=.5P. Retain five pairs before S'=S+HS,H'=HH.
For a scalar endpoint log score and adjoint U=X/D (elementwise
endpoint count over probability), D=CP gives direct adjoint CᵀU for P
and U Pᵀ for C. For C=row_normalize(R), R=S+H, use

    barR = (barC - rowsum(barC * C)) / rowsum(R).

This is the constrained derivative; for nonnegative marked **counts**
use the unnormalized polynomial R in place of C on stochastic P, where
rowsum(R)=1 identically. Then barR=barC and both terminal adjoints
equal barR. Reverse each doubling with incoming adjoints A,B:

    barS = A + Hᵀ A,    barH = A Sᵀ + B Hᵀ + Hᵀ B.

Add .5 barH_initial to the direct P adjoint and multiply elementwise
by P. Every marked polynomial occurrence now contributes once. For
the inner read use U=fᵀ eᵀ with f a row and e a column as in the
key note; reattach rejection counts to the resulting departure masses.
This costs five reverse levels, not path enumeration. Chain-rule
adjoints here compute analytical EM counts, with no neural optimizer.

## 7. Exact alternative augmentation: move normalizers into latent failures

The counterexamples concern a **fixed choice** of complete data. Changing
the augmentation can turn even K and fractional GIS gates into simple
rows while preserving the observed conditional law. The new E-step
must use the same snapshot for observed and artificial hidden variables.

**Key.** For a fixed prefix with multiplicities c and m=max c, propose
y from normalized K_r and accept with probability c_y/m. Choose a
uniform occurrence of that type on success. Success probability is
z/m, z=c·K_r. Each occurrence then has probability K_ry/z, as required.
Given a successful draw (even when its identity is observed), failures
precede it independently with mean count vector

    F_y = K_ry (m-c_y)/z.

Multiply by expected successful route uses and sum over prefixes. The
augmented categorical counts are N_K + K * sum_t uses_t m_t/z_t - M_K
(row broadcast, old K). This uses the existing scan plus one scalar
reduction per route. Its row mass is sum_t uses_t m_t/z_t. Therefore
the exact unregularized batch EM step is K+(N_K-M_K)/mass. Absent
keys still receive failed draws. A singleton support has zero score.
Tiny z can make the huge artificial mass almost halt learning.

**Emission.** Use B_s as the categorical proposal and fix the scale of
every gate w_gy in (0,1]. Write w_gy=exp(-a_gy), a>=0. Conditional
on proposed y, draw independent Poisson variables

    Z_g ~ Poisson(f_g a_gy)   for the non-site features.

Accept iff all are zero. The probability is D_y=prod_g w_gy^f_g,
including fractional trace without discretization. Overall success
probability is z=B_s·D. Repeating proposals yields exactly B_sy D_y/z.
For each frozen case of mass u, the expected number of failed proposals
of type y is u B_sy(1-D_y)/z. Add these to observed successful counts
to get proposal counts J_xy. All Poisson counts vanish on success;
unconditional first moments therefore give the failure totals directly:

    B'_sy proportional to sum_{x:site=s} J_xy
    R_gy = sum_x u_x B_sy f_xg a_gy / z_x
    E_gy = sum_x f_xg J_xy
    a'_gy = R_gy / E_gy.

For E=0 keep the old rate. The complete log-rate term is
R log a - E a. These expectations need no simulated draws. Gate
exposures E are per **cell**, so a rate plus one mass per row does
not generally suffice. Keeping E per cell and exact fitted rates
recovers R; a fixed prior can be accounted for separately. In the
interior, E-R/a equals the original GIS score N-M. At a=0 the rate
is absorbing under this augmentation: initializing gates at one as in
R68G would freeze them. Instead choose strictly positive initial rates
by a common row shift preserving the initial probabilities. Do not
reset the gauge while reconstructing accumulated counts. Smaller gate
scales can make acceptance extremely rare; only the observation law,
not update speed, is gauge invariant.

**Row-only variant for gates.** Split each gate into a categorical
proposal w_g over the vocabulary (row normalization is an allowed
gauge). For a fractional f in (0,1], draw a positive integer N with
probability generating function `1-(1-t)^f` (Sibuya law; its binomial
coefficients alternate to give nonnegative probabilities summing to
one). Draw iid from w_g, stopping on the first match to y or after N
trials. Success probability is w_gy^f. Skip f=0. Test the gates in a
fixed order, aborting the proposal on the first failure. The resulting
accepted token has the same law. Expected draws until stopping are
w_gy^(f-1), finite for positive w even though E[N] can be infinite.

For one observed case let q_y be the posterior of the accepted token
(usually a point mass), p_y=B_sy D_y/z and A_gy the product of earlier
gate pass probabilities. For gate g, f=f_xg>0, each attempted proposal
has unconditional expected categorical counts
`w_gu sum_y B_sy A_gy w_gy^(f-1)` for draw type u (stopping-time
identity). Subtract the unconditional successful-proposal contribution
and add the observed one. Conditional on gate success, the expected
draw count of u is

    L_yu = (1-f) w_gu / w_gy + f 1[u=y].

Indeed the derivative of log success with respect to normalized row
logits is f(1[u=y]-w_gu), and the mean number of draws conditional on
success is `1+(1-f)(1-w_gy)/w_gy`, obtained from the generating
function. Hence augmented counts per unit case mass are

    J_gu = w_gu sum_y B_sy A_gy w_gy^(f-1) / z
           + sum_y (q_y-p_y) L_yu.

They are nonnegative by construction and sum to a row mass c_g.
Equivalently J_gu = c_g w_gu + f(q_u-p_u). For the B proposal use
J_sy=B_sy/z + q_y-p_y. Sum over cases, including posterior site
weights. Thus all these augmented M-steps can be represented by fitted
categorical rows plus one total each. This is **exact frozen augmented
EM**, not exact historical GIS. It may be impractical: uniform 1024-way
normalized gate rows with three gate feature units give z=1024^(-3);
the B proposal alone averages over a billion attempts. Analytic counts
avoid runtime enumeration but not this statistical inertia. Compute
score corrections separately to avoid cancellation. Prefer the quadratic
or bounded GIS proposals as practical controls before using this variant.

## 8. Falsification protocol, not yet run

Use training-only tiny fixtures to enumerate proposals and key supports;
compare exact frozen objective differences, gradients, directional
curvatures, KL bounds and update certificates in FP64. Include repeated
keys, singleton support, fractional trace, absent rows, gauge shifts,
unbalanced masses, rejection and zero movement. At lambda=mu=0 match
the R68G log update in identical gauge and clipping conventions. Then
compare batch-only, row-bound and exact replay on matched windows with
held-out BPB, old/new loss, lagged evidence swaps, wall time, extra
memory and SSD reads. Compare recursive centers against explicit sums of
frozen quadratics, and finite marking against polynomial enumeration,
including the identity kernel. For augmented updates compare the analytic
counts to tiny rejection examples, verify the score identity and monitor
effective proposal mass per successful draw. No bound here changes exact future closure or
guarantees better generalization. Infinite geometric credit with finite
doubling remains an approximation to the E-step.

## 9. Predeclared ClimbMix pilot

`scripts/srn_row_train.py` compares `batch` (R68G GIS with capped
credit), `quadratic` (section 5), and `protected` (section 3). All
use the same deterministic base initialization, independent of earlier
checkpoints. Each takes the first 512 consecutive 32×64 batches from
the R59 training stream, or 1,048,576 targets. Score the same 262,007
held-out bytes with the unchanged predictor; measure lagged prefix swaps
at positions 48–63. The short run cannot establish full-shard ordering.

Both memory variants use lambda=.99 per batch (half-life ~69 batches).
Each stores 86 FP64 masses, 688 bytes including checkpoint resume;
the batch control reserves the same zero buffer for schema consistency.
Quadratic takes the full step without box clipping. Protected uses
discounted past curvature only in its root, with 18 bisections and
the R68G damping schedule and log box. No historical stationarity
assumption is made. All arms retain current-batch categorical and
acceptance updates, and use the section 6 polynomial marking on both
the outer gaps and the inner reads. The old R68G runner is untouched.

Before scoring, check against FP64 polynomial enumeration, compare
the MLX inner counts to the infinite-law implementation within FP32
tolerance, check one explicit quadratic center and the penalized scalar
bound, causality, score agreement, exposure conservation and continuation
after reload. Replay each saved model from disk. The rejection variants
of section 7 are not part of this experiment.

## 10. Pilot results

| Update | BPB | prefix swap Δbits/token | TV | training s |
|---|---:|---:|---:|---:|
| Batch GIS | 3.194884 | +0.00002685 | .001651 | 6.90 |
| Quadratic | 3.892718 | +0.00000826 | .001940 | 6.66 |
| Protected GIS | 3.918821 | +0.00001153 | .001925 | 10.26 |

Guard, independent FP64 polynomial checks, causal and exposure checks,
split hashes, update checks and disk replay passed. Sampled worker peak
535.7 MiB. Single seed, no uncertainty estimates. Larger TV here did
not imply more predictive benefit. These updates underperform batch GIS
by 0.698 and 0.724 BPB. No full-shard extrapolation.

Scale diagnostic (illustrative, not a fitted estimate): under constant
exposure C, L=4 and discount .99, H approaches 200C. If a coordinate's
score is C/1024, the quadratic step approaches 1/204800 log units.
Protected GIS adds damping after the curvature penalty. A useful next
control is an ablation of penalty strength with identical eta and a
measurement of actual log steps per frequency bin. The pilot alone
does not isolate historical forgetting or the cause of R68G's late drift.
