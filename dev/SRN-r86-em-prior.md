# R86 literature review: minimum responsibilities and depth routing

[R85-D](SRN-r85.md) combines two established operations: fixed sharing of
predictive mass and a posterior-regularized E-step. The closest mathematical
precedent for **both** maps appears in online learning. The closest modeling
precedent for the collapse question is a conditional mixture trained by EM.
The sources below do not establish priority for the particular combination
on a shared recurrent trajectory.

## Constrained EM: what gets a minimum?

[Graça, Ganchev & Taskar (2007), *Expectation Maximization and Posterior
Constraints*](https://repository.upenn.edu/bitstreams/ebbdf4f7-1a41-49fc-8c37-bf0436db0c64/download)
introduced constraints on latent posteriors during EM.
[Ganchev et al. (2010), §2.6, Eq. 8](https://www.jmlr.org/papers/volume11/ganchev10a/ganchev10a.pdf)
give the precise E-step: minimize `KL(q || pθ(latent | observed))` over
the admissible distributions. For R85 the observed variables include the
training target. Each constraint is an expectation inequality
`E_q[-1{D=d}] ≤ -a`, one per token and depth. A bound on expected counts
over the batch would allow zero credit on individual tokens.

For a fixed prefix and common cache, write `b_d = log π_d + log P_d(y)`,
`M = Σ exp(b_d)` and `r_d = exp(b_d)/M`. Substitution gives the
[R85 objective](SRN-r85-projection.md):

    min_{q ∈ C} Σ q_d (log q_d − b_d)
      = −log M + min_{q ∈ C} KL(q || r),   C = {q ≥ a, Σ q_d = 1}.

For positive `r` and `0 < a < 1/K`, stationarity on free coordinates
gives `log(q_d/r_d)+1+λ=0`. Complementary slackness then gives
`q_d=max(a,c r_d)`, with `c=(1−|A|a)/Σ_{d outside A} r_d` for the
active set `A`. Strict convexity gives uniqueness. Clipping once and
normalizing can push clipped entries back below the minimum. The exact
projection leaves every feasible `r` unchanged.

The optimized loss has derivative `−q_d` with respect to `b_d`. Thus
detaching the optimizer while differentiating the joint scores gives the
correct first derivative. A minibatch Adam step gives no EM monotonicity
guarantee. The minimum applies to variational credit; the Bayes posterior
`r` can still approach zero as an exit's relative likelihood vanishes.

## Two exact map correspondences

[Lu & Zhang, *Adaptive and Efficient Algorithms for Tracking the Best
Expert*, discussion around Eq. 7 and Proposition 1](https://arxiv.org/pdf/1909.02187)
present fixed share and projection updates side by side, following
Herbster & Warmuth. Mapping their intermediate weights `w` to R85:

* **Prior.** Fixed share sends fraction `α` to the other experts:
  `(1−α)w_d + α(1−w_d)/(K−1)`. Set `α=(K−1)a` and
  `w=softmax(g(x))`. This gives `π_d=a+(1−Ka)w_d` exactly.
  At `K=4, a=.05`, sharing 15% among the other exits equals mixing
  20% uniform over all four. The two percentages use different conventions.
* **Training credit.** Their Eq. 7 projects onto the clipped simplex
  using the negative-entropy Bregman divergence, equal to `KL(q || w)`
  on normalized vectors. Set the coordinate bound to `.05` and `w=r`.
  This is exactly R85's E-step. Applying fixed share here instead would
  move even a feasible nonuniform posterior toward uniform.

These identities concern the maps. Online tracking updates weights across
rounds; R85 computes a fresh causal gate per token, evaluates every depth,
mixes vocabulary probabilities and commits D4 LastKV. Tracking regret
bounds do not transfer. Only `π` is available before observing `y`.

## What collapse evidence supports

[Shen et al. (2019), *Mixture Models for Diverse Machine Translation*](https://proceedings.mlr.press/v97/shen19c/shen19c.pdf)
use the same conditional Bayes responsibility `π_d P_d(y)/M` for a
sentence-level latent expert. They distinguish undertrained components
(D1) from components producing similar translations (D2). R85's minimum
directly limits the loss-weight mechanism behind D1. For a counterexample
to protection against D2, let all four exits emit the same distribution:
then `r=π=q`, the penalty vanishes and the mixture is independent of the
gate. Even perfectly balanced credit is compatible with identical exits.

[Shazeer et al. (2017), §4, Eqs. 6–7](https://arxiv.org/pdf/1701.06538)
describe self-reinforcing gate imbalance and penalize the squared
coefficient of variation of `Importance(X)=Σ_{x∈X} G(x)`. Equal batch
totals can arise from disjoint one-hot assignments. This sparse routing
penalty supplies neither per-token guarantee in R85.

**Interpretation.** R85's same-cache learned, uniform and rotated gate
comparisons address whether input-dependent routing helps prediction.
They do not isolate either floor's training effect. A defensible claim is
that R85 bounds predictive weights and direct supervision separately.
Gradient norms, functional diversity and improved validation likelihood
remain empirical questions. No exact earlier application of both maps to
per-token recurrent depth was verified in these sources.
