# CFN R103: learning when to enter and leave the neural n-gram

Design proposal. R102 depended strongly on its local filter, but removing
that filter also changed subsequent field writes. Give local prediction
its own normalized distribution and measure whether the history of the
two experts' predictive errors helps allocate probability to the next token.

## One latent state per target

Let `H_t = x_<t`. Expert N is a learned neural n-gram: embed the last
`n-1` token IDs with position, mix with a feedforward network and project
to vocabulary logits. Pad only at sequence start. No contextual embeddings,
field reads or recurrent gate inputs enter N. Expert F uses the causal
field, including any local branch declared in its specification. Both
advance on every observed token, even at negligible mixture weight. Their
states are deterministic functions of the observed prefix shared across
all latent paths. A state-dependent decision to skip a field write would
break this two-state marginalization.

Use a separate binary chain `z_t ∈ {N,F}` across tokens, distinct from
R102's four address channels across refinement rounds. For `t>1` let
`a_t=P(F_t|N_{t-1},H_t)` and `b_t=P(N_t|F_{t-1},H_t)`. Learn two affine
logits from prefix features (e.g. normalized suffix and field summaries
at the preceding input position), with separate intercepts. Map each
through `ε + (1−2ε) sigmoid(logit)` for fixed `0<ε<1/2`. Start with
intercepts alone as a control. Learn an independent initial F probability
`π` with the same bounds. In row order N,F:

    A_t = [[1−a_t, a_t], [b_t, 1−b_t]]
    P(x,z) = π₀[z₁] e₁,z₁(x₁) ∏_{t=2}^T A_t[z_{t−1},z_t] e_t,z_t(x_t)
    π₀ = [1−π, π],     e_t,j = softmax(logits_t,j)

This is an autoregressive model with an input-dependent HMM. Prefix
features may include previous observed log scores. Keep them independent
of sampled paths. With `r_t=P(F_t|x_≤t)` and `q_t=P(F_t|H_t)`, summing
the two incoming paths and then conditioning gives

    q₁ = π
    q_t = (1−r_{t−1}) a_t + r_{t−1} (1−b_t)       (t>1)
    p_t(v) = (1−q_t) e_t,N(v) + q_t e_t,F(v)
    r_t = q_t e_t,F(x_t) / p_t(x_t)
    logit(r_t) = logit(q_t) + log e_t,F(x_t) − log e_t,N(x_t).

After a confident N posterior the next F prior approaches `a_t`; after
a confident F posterior the next N prior approaches `b_t`. Evidence can
reverse either decision. With constant rates, the latent mean run lengths
are `1/a` in N and `1/b` in F; the stationary F mass is `a/(a+b)`.
Holding rates fixed, `∂q_t/∂r_{t−1}=1−a_t−b_t`. Equal rows erase memory;
a negative derivative favors alternation. Neither persistence nor a
minimum dwell time follows from the probability floor.

**Score or sample from `p_t` before updating `r_t`.** In shifted training
the input ending at `x_{t−1}` predicts `x_t`; the gathered target scores
affect routing only from `t+1` onward. During generation feed back the
actual sampled token. Carry the posterior across contiguous chunks,
reset at independent sequences, and leave all states unchanged on padding.
An observed but unscored prompt still updates the filter. Never use a
posterior-weighted current score, future-smoothed gate or best-expert
selection for evaluation.

## Fitting and interpreting the switch

Minimize `−Σ_t log p_t(x_t)` through the forward recurrence. For a fully
scored sequence this is exact marginal NLL. Holding earlier filter values
fixed, the current loss derivative with respect to `logit(q_t)` is
`q_t−r_t`; the direct expert logit gradients are their softmax residuals
weighted by `1−r_t,r_t`. Full backprop also credits later predictions.
Detaching the posterior at chunk boundaries preserves forward scores but
truncates that credit. Declare any such truncation.

For diagnostics, the filtered transition mass at `t>1` is

    J_t(i,j) = [1−r_{t−1},r_{t−1}]_i A_t(i,j) e_t,j(x_t) / p_t(x_t).

Report N→F and F→N separately, alongside occupancy and predicted hazards.
These are prefix-conditioned expectations. Exact full-sequence expected
counts require backward messages and belong only in training or offline
analysis. Changes in which expert has majority weight are a different
statistic.

## Identifiability and controls

For fixed distinct expert distributions the map from `q` to the mixture
is injective. Its per-token Fisher information for `q` is
`Σ_v (e_F(v)−e_N(v))² / p(v)`. Identical emissions supply zero immediate
information; a single observed token does not reveal the mixing weight.
Even given `q_t,r_{t−1}`, one equation cannot identify two free rates per
prefix. With constant rates and known priors, variation in `r_{t−1}`
identifies the intercept `a` and slope `1−a−b` in principle. With learned
features, limited occupancy or correlated features can leave either row
weakly constrained. Jointly trained F may learn to duplicate N. Distinct
input restrictions anchor the names without guaranteeing unique regimes.

Compare the following on the same sequence boundaries and training budget:

1. N alone, F alone and a learned constant convex mixture.
2. Equal transition rows with the same prefix features (a memoryless
   contextual gate), then a constant two-rate filter and the full filter.
3. Freeze the same independently trained experts for the gate comparison;
   repeat joint fitting separately. Fit gates on training data only.
4. Replace `r_{t−1}` by `q_{t−1}` at replay to isolate observation
   feedback, keeping all other features fixed. This intervention measures
   reliance; compare retrained controls for predictive value.

Report paired sequence BPB differences, expert disagreement, both row
occupancies, hazard saturation and seed variation. Charge both vocabulary
heads and the sequential filter. A gain over a static mixture alone does
not establish a benefit from persistent latent state.

## Numerical precision

Use FP32 log-softmax per head and store both normalized log posterior
entries. Predict each log prior via two-term `logsumexp` over predecessor
log posterior plus log transition. Add the observed log emissions, take
`logsumexp` for the log score, then subtract it from both entries. Use
`log1p(−u)` for complements of bounded rates. Choose a representable floor
(proposed `ε=10⁻⁴`) before fitting; it constrains the model. Do not clip
posterior odds or exponentiate long products. For bounded priors the
mixture loss exceeds the better expert's token loss by at most `−log ε`
nats. This is a worst-case bound, not a quality estimate.

Keep emission temperature at one for the primary comparison. A learned
temperature can trade against logit scale; tempering only the evidence
ratio changes the Bayesian update. If calibrating frozen heads, normalize
each transformed distribution and use it consistently in scoring and
filtering. For future verification compare short FP64 path sums against
the recurrence, check chunk continuity and ensure changing `x_t` leaves
`q_t,p_t` invariant. No implementation, integrity run or scores here.
