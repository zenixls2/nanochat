# R86: when can a depth mixture beat fixed depth?

## Scope after checking prior work

[DMO §3.2, eqs. 4–5](https://arxiv.org/html/2612.14712v1) already
gives the depth posterior and the identity `expected CE = mixture NLL +
KL(prior || posterior)`. Do not claim either as new. Removing both
floors in R85 recovers DMO's objective given the same predictive model.
See [depth literature](SRN-r86-depth-prior.md) and [constrained EM
precedents](SRN-r86-em-prior.md). The constraints change
the objective, but KL projection itself is classical. Compare with DMO
on identical weights, training budget and cache before claiming benefits.
[Mishra et al.](https://arxiv.org/abs/2610.09013) distinguish depth
selection from physical cache savings. [Final-loop mixtures](https://arxiv.org/abs/2612.04683)
also motivate a width-matched control. These are preprints.

## Primary endpoint: counterfactual group accuracy

Following [contrast consistency](https://aclanthology.org/2020.findings-emnlp.117/)
and [GSM-Symbolic](https://arxiv.org/abs/2410.05229), define a group of
four variants per independent base instance at known minimum hop count k:
original, entity renaming, irrelevant distractor, and a change to a
required premise that changes the correct endpoint. Balance single-token
candidate identities and positions, test rotated choices, keep all
variants in the same split. Separate unseen relation compositions and
templates; use the same length limit, identical prefix and answer support
for both models. No truncation of necessary evidence. For a controlled
single-token endpoint use the highest full-vocabulary probability among
the same candidates; a tie for correct counts as failure. Report full
vocabulary accuracy separately. For multi-token answers preregister exact
generation or compare full terminated-string likelihoods by replay;
mix per token, not once per answer.

Let `m_g` be the smallest correct-minus-rival score over every variant
and every incorrect candidate in group g. Define `RA_k = mean_g 1[m_g>0]`
and macro average across predeclared k. Also report per-item accuracy,
cost and the two directions of paired disagreements. This measures robust
task behavior; it cannot identify the internal algorithm. For fixed models
`ΔRA = Pr(repair) − Pr(regression)` exactly. At one k, for n independent
groups paired differences are in [-1,1], so a one-sided Hoeffding lower
bound is `Δhat − sqrt(2 log(1/δ)/n)`. Use exact paired discordance tests
or group intervals, correct multiple k and freeze the comparison before
testing. Avoid significance claims on the reused ClimbMix slice.

## Margin certificate: where allocation can help

At a fixed causal history write `a_vd = p_d(y) − p_d(v)`, using the
original vocabulary probabilities. For each rival the mixture margin is
`π·a_v`. Suppose the router sees a particular feature class shared by
several contexts and must give them the same weights. Stack their rival
rows into A. With a floor e the best common worst-case margin is the LP

    m*(e) = max_{π≥e, Σπ=1} min_j (Aπ)_j
          = min_{λ in simplex} [ e Σ_d b_d + (1−De) max_d b_d ],
            b = λᵀ A.

Proof: the minimum row equals minimizing over row mixtures. Substitute
`π=e1+(1−De)w` and exchange finite bilinear min and max by minimax.
Maximizing over w selects a largest coordinate. Thus the value is
nonincreasing, concave and piecewise linear in e. Positive value is
necessary and sufficient for simultaneous strict success with a free
common gate. A dual witness with value ≤0 rules it out. A label-derived LP
is a feasibility analysis only, never a benchmark predictor. For multiple
feature classes a shared linear softmax router need not realize every
individually feasible gate.

Concrete existence example: two input classes separable by the first
state. Each has two candidates. On the first class D1 has correct
probability .8 and all other exits .4; on the second D4 has .8 and
others .4. Fixed D3 fails both. An input-only router assigning .7 to
the specialist and .1 to each other wins both (.68). These are realizable
by finite logits at floor .05. This is an example against fixed outputs,
not a proof against retrained R81. Conversely identical exits cannot gain.

For a reference gate π* that achieves group margin m>0, any router whose
maximum within-group L1 error is below m preserves all decisions since
`|a_vd|≤1`. This gives a sufficient improvement condition: the fraction
of groups with certified positive slack exceeds R81 group accuracy.
Equivalently count certified repairs and upper-bound losses on groups
already solved. Use train/calibration only for choosing e or router.

## Frozen R85: a falsifiable bound on reallocation

On a fixed set of shifted tokens let `a` be the raw pre-floor router
softmax (rows), `L_td = p_td(y_t)` with fixed D4 history. Allow a common
4×4 row-stochastic remap R, predictions `π=aR`. A minimum entry e in
R ensures the same prior floor. Original R85 is `R=.05·11ᵀ+.80 I`.
For `F(R)=mean_t log Σ_d π_td L_td` the Hessian along any direction H is
`−mean_t [(a_t H L_t)/(a_t R L_t)]² ≤ 0`. The gradient G is the mean
outer product `a_tᵀ L_tᵀ/(a_t R L_t)` with L_t a column. Hence at any
fixed feasible R, by concavity and rowwise linear maximization,

    max_U F(U) − F(R)
      ≤ Σ_i [e Σ_j G_ij + (1−4e) max_j G_ij − Σ_j G_ij R_ij].

This is the [Frank–Wolfe gap](https://proceedings.mlr.press/v28/jaggi13.html).
It also bounds the floor-free class when evaluated with e=0. Convert
nats/token to BPB with `N/(bytes ln 2)`. This is an empirical bound,
conditional on the stored features and scores, not a population guarantee.
No validation-derived optimizer is deployed. If the lower bound on BPB
exceeds R81, no fixed remap in the class suffices. Otherwise the bound
is inconclusive. A different first-state router, new exits or changed
cache falls outside the class.

### Result on the frozen R85 checkpoint

`scripts/srn_r86.py` fits only R on the 397 reserved training batches
(813,056 targets), using Frank–Wolfe with bounded line search. Frozen D4
history, reused shard 06542, 103,680 tokens / 262,007 bytes. R85 replay
2.11545427 BPB; the calibrated map achieves 2.11530597. At this map,
the empirical tangent gives the following ranges for the optimum:

| Allowed remaps | Lower bound on BPB | Achieved BPB |
|---|---:|---:|
| All rows ≥ .05 per entry | 2.11526394 | 2.11530597 |
| Any row-stochastic R | 2.11483994 | 2.11530597 |

Both lower bounds exceed R81-D3's recorded 2.110040. Thus even using a
common map with *no* predictive floor cannot close the gap on this slice.
Includes every constant reweighting, since rows may all be identical.
The bound is analytic in the fixed numerical scores; calculations used
FP32 MLX and FP64 reductions, not interval arithmetic. Removing a floor
when **retraining**, nonlinear routing and accuracy are separate questions.
One guard pass for this run: pin and split checks, label intervention,
independent likelihood, derivative and tangent fixture, RSS 670.8 MiB.
R81 saw 99,117,056 training targets vs 98,304,000 + 813,056 calibration
for R85. This is a comparison of recorded models, not equal backbone training.

### Positive direction: test a new causal feature before retraining

Let M be the current predictor and N use a candidate gate with access
to a new feature, e.g. movement from loop 1 to 2 at the **current shifted
input**. Both must use the same history. Let `z=N(y)/M(y)−1`,
`μ=E z`, `v=E z²`. Mix the gates with coefficient `0≤t<1`. The gain
in nats/token is `G(t)=E log(1+t z)`, concave with derivative μ at zero
for a finite evaluation set. Thus μ>0 is necessary and sufficient for
some positive gain along this segment. It is not enough to beat R81.
For `u≥−t`, integrating the derivative of `u−log(1+u)` gives
`log(1+u) ≥ u−u²/[2(1−t)]`. Therefore

    t μ − t² v/[2(1−t)] ≤ G(t) ≤ t μ.

To beat R81 starting from original R85, it suffices that the lower bound
exceed `(2.11545427−2.110040)·262007·ln(2)/103680 ≈ .009484` nats/token.
When μ,v>0 the lower bound is maximized at `t=1−1/sqrt(1+2μ/v)`.
Fit the candidate and choose t on training/calibration only. On a new
split compare actual paired gains and use the new baseline gap there.
If the certificate fails, direct gain can still pass.

For answer accuracy the analogous test is linear, not logarithmic.
For any question group and every variant/rival row, let m and n be
the signed probability margins of M and N. Intersect `[0,1]` with
all half-lines `m + t(n−m)>0`. The resulting interval is **exactly**
the t's that solve the full group for single-token endpoints. A sweep
of interval endpoints over training groups maximizes empirical group
accuracy with one global coefficient. Lock it before testing; compare
the held-out number of covered groups with the number solved by R81.
Empty intervals expose incompatible repairs. This matches the actual
decision rule, unlike maximizing depth entropy. It requires no test-time
answers and gives no guarantee of generalization without held-out evidence.
