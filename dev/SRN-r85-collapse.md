# R85 proposal: does depth lose credit or predictive diversity?

Treat depth `D ∈ {1,2,3,4}` as a fresh latent readout choice for each
shifted token. Let `x` denote the available prefix and cache, and `P_d`
the full [R84](SRN-r84.md) vocabulary distribution after marginalizing
the two endpoint heads at exit `d`. Depth and endpoint are distinct.
Keep the shared trajectory and a declared fixed KV commit independent
of `D`. Otherwise the next prefix has latent histories and this local
sum no longer marginalizes the sequence model.

For a learned prior `a(x)` (e.g. softmax from the first causal state),
define the prediction and exact credit for observed token `y`:

* `M(v|x) = Σ_d π_d(x) P_d(v|x)`
* `r_d(x,y) = π_d(x) P_d(y|x) / M(y|x)`

Mix probabilities using log-sum-exp. Only `π` predicts; `r` requires
the answer. Neither posterior weights nor best observed depth may
select exits, write caches or score predictions. R84's four supervised
losses are a separate training baseline.

## Two failure modes

**Starvation:** an exit gets little direct likelihood gradient because
`r_d` is persistently small. Check whether `π_d` was already tiny or
`log r_d − log π_d` fell because the exit predicted poorly. Inspect
early training and conditional slices: confident assignments with
balanced aggregate use can indicate specialization. Shared weights can
still change a starved exit through other rounds.

**Identical experts:** if all `P_d` coincide, `r = π` and changing
depth weights has zero predictive effect, even with perfectly balanced
credit. Agreement on one observed token is insufficient. Measure
pairwise full-vocabulary JS and TV across depths, and separately between
endpoint heads within each depth. Small transition contrast erases
path history but need not erase depth differences. Both failures can
coexist; distinct exits can also be uniformly worse.

## Matched training controls

Use a paired 2×2 design with prior floor `f ∈ {0,.05}` and posterior
credit floor `g ∈ {0,.05}`. Here .05 means a minimum **per depth**,
so four depths reserve 20% in total. A 5% uniform admixture would
instead guarantee only .0125 each.

1. `π_d = f + (1 − 4f) a_d`. Use this normalized prior in training
   and evaluation. It guarantees exposure, not a posterior minimum.
2. Compute exact `r` under that prior. Set `q_d = g + (1 − 4g) r_d`
   for training only. To isolate emission credit, differentiate
   `−Σ_d [stop(r_d) log π_d + stop(q_d) log P_d(y)]`.
   At `g=0` this gives the exact marginal NLL gradient. Otherwise it
   is a surrogate adding uniform exit supervision to the emission
   update; the router still receives exact direct credit. Shared
   features couple the updates. Using `q` for both terms would also
   regularize the router and merits a separate arm. Never report the
   surrogate as NLL or `q` as the Bayesian posterior.

Pair initialization, data order, cache draws, masks, optimizer, token
budget and checkpoints across arms and seeds. Include unchanged R84
and a fixed uniform depth mixture trained by marginal NLL. Compare
each floor with the other held fixed and report their interaction.
Track raw `r` even when `q` is balanced by construction. A recovery
in raw credit, diversity and held-out utility after early starvation
supports the credit hypothesis; a change in `q` alone proves nothing.

## Evaluation and cost

* Freeze weights and branch from identical incoming D3 histories.
  Compare learned, uniform, training-set mean prior and each forced
  exit. Replace the prior with one from an earlier independent prefix
  to disrupt alignment while retaining realistic weights. Compare
  floor on/off at frozen logits separately from retraining. Hold the
  endpoint mechanism fixed, then repeat with R84's equal incoming
  endpoint mass control to isolate path persistence.
* Record per-depth mean and quantiles of `π,r,q`, near-zero fractions,
  entropy per row versus entropy of mean usage, and direct per-exit
  gradient norms before summing shared gradients. Track `KL(r || π)`
  alongside unweighted pairwise JS: a concentrated prior can hide
  differences. Report signed paired token gains and BPB (summed target
  bits divided by scored bytes), with document-block uncertainty and
  seed spread. Use validation for choices, reserve untouched evaluation
  documents, exclude MATH-500 and label reused validation explicitly.
* Repeat deployment comparisons on each policy's own histories.
  A D3 commit still costs at least three rounds. Exact mixture scoring
  needs all four exits; `Σ d π_d` is an expected sampled index, not
  executed work. Sampling one exit changes log loss by Jensen's
  inequality. A causal early-stop policy needs its own evaluation
  using only executed features and physically skipping work.
* Count executed rounds, active rows, KV writes, head projections and
  vocabulary normalizations. Packed projections, masked rounds and
  chunk-wide synchronization can erase nominal savings. Measure warm
  synchronized prefill and decode separately at matched batch sizes,
  compilation and hardware against fixed D2/D3/D4. Keep full-distribution
  diagnostics outside timing. R84's published timing control used R83
  weights and cannot establish an R85 speedup.

Research proposal only. No tests or runs. New training, inference and
scoring paths require integrity coverage and guarded checks before use.
