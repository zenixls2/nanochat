# R86 literature note: what does a depth prior control?

[R85-D](SRN-r85.md) always runs four rounds and commits D4 LastKV.
Given the causal prefix and common cache `x`, `p_d` is the vocabulary
distribution at round `d`, with endpoint heads already marginalized.
The first state predicts `π = .05 + .80 softmax(g(x))`. For each token:

    M(y|x) = Σ_d π_d p_d(y|x)
    r_d = π_d p_d(y|x) / M(y|x)
    L85 = -log M(y|x) + min_{q_d ≥ .05, Σq_d=1} KL(q || r)

Only `π` mixes predictions. The observed target enters `r` and the
[constrained training credit](SRN-r85-projection.md) `q`. A floor on
`π` alone cannot bound `r` away from zero. The extra loss vanishes
whenever every `r_d ≥ .05`, even with the prior floor active.

## Closest recurrent language models

* [Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model](https://arxiv.org/html/2612.14712v1)
  derives the token mixture from sequential exit probabilities and
  optimizes `-log M` directly. Its derivative with respect to each
  exit's cross-entropy, holding the gate fixed, is `r_d`. This is the
  closest objective: removing R85's credit constraint gives DMO's loss
  for the same gate and exits. R85 uses a first-state categorical gate
  and replaces `r` by constrained `q` in that derivative. Sequential
  stopping and marginal prediction can agree in one-token law without
  having the same compute cost or future cache.
* [Scaling Latent Reasoning via Looped Language Models (Ouro)](https://arxiv.org/html/2510.25741v2)
  uses a learned exit distribution and, in its entropy-regularized
  stage, expected next-token cross-entropy minus `β H(π)`. Up to a
  constant this adds `β KL(π || uniform)` to expected loss. The paper
  also describes later exit supervision using loss improvements.
  For identical exits and gate, expected CE alone equals
  `-log M + KL(π || r)`: it assigns direct credit `π`, whereas R85
  optimizes credit over the floored simplex. Entropy encourages spread
  without imposing a minimum share.
* [Scaling up Test-Time Compute with Latent Reasoning (Huginn)](https://arxiv.org/html/2502.05171v1)
  samples a recurrence count, reads out at that depth and backpropagates
  through only the last portion of the recurrence. The sampling law
  controls training exposure to depth. It supplies no learned per-token
  mixing weights for a four-exit prediction.

## Earlier formulations

* [Depth Uncertainty in Neural Networks (DUN)](https://arxiv.org/html/2006.08437)
  places a categorical prior on a **dataset-wide** subnetwork depth.
  Its evidence sums `p(d) ∏_i p_d(y_i|x_i)` over depths. A shared
  variational categorical posterior approximates the depth posterior
  and weights predictions. R85 instead multiplies token-local sums
  along a given cache trajectory; it never carries a posterior over a
  single model depth across examples.
* [PonderNet: Learning to Ponder](https://arxiv.org/html/2107.05407)
  turns stepwise conditional halting probabilities into a stopping-time
  distribution. Training averages reconstruction losses under that
  distribution and penalizes KL to a geometric prior. Sampling a halt
  can save computation. The geometric reference is distinct from R85's
  input-conditioned predictive prior; R85's KL is to the target-informed
  posterior and imposes no cost for running another round.
* [Multi-Scale Dense Networks for Resource Efficient Image Classification](https://arxiv.org/abs/1703.09844)
  studies returning the latest available classifier when interrupted,
  and separately allocating a batch budget.
  [Learning Anytime Predictions in Neural Networks via Adaptive Loss Balancing](https://arxiv.org/html/1708.06832v3)
  weights intermediate losses inversely to their running means.
  These are precedents for useful intermediate predictions and balancing
  supervision. Loss weights need not define a predictive distribution.

## Implication for interpreting R85

The same-cache learned versus uniform comparison in R85 changes the
inference weights of one trained model. It does not isolate the training
benefit of either floor. To separate them, cross prior floor `{0, .05}`
with credit floor `{0, .05}` at matched training budget and cache policy.
Score the causal mixture in every cell. A claim about anytime performance
would additionally require scoring genuinely interrupted runs with an
available cache commit and measuring their cost. Mean readout depth alone
cannot establish a compute saving.
