# R85-D: per-token latent depth with protected supervision

Fix D=4 and use the four conditional distributions from R84. Given the
first normalized loop state at a shifted input, compute
`pi = e + (1-4e) softmax(u1 W + b)` with zero-initialized W,b and
`e=.05`. This chosen floor leaves 80% of the prior assignable and caps
any one share at 85%. It is a design parameter, not a fitted optimum.
At inference return the arithmetic mixture of **probabilities** under pi.
Always execute four rounds; commit D4 LastKV. This marginalizes local
readout depth conditional on a common cache, not future cache trajectories.
The cache draws used for training stay identical to R84.

For `s_d=log(pi_d)+log(P_d(y))`, training minimizes per token

    min_{q: q>=e, sum(q)=1} sum_d q_d (log q_d - s_d).

This is mixture NLL plus a KL penalty for an infeasible posterior.
The minimizer is `max(e, c exp(s))` with the normalizing multiplier c.
Fix every sub-floor coordinate, reallocate the remaining mass in the
same proportions and repeat at most three times. Subtract max(s) first;
at least one maximum stays free. By the envelope theorem the derivative
in s is exactly `-q`. Stop gradients through q only. Apply ordinary
first-order Adam to all weights, including the router. This is a
constrained variational E-step and an approximate parameter update;
no monotonicity claim. With e=0 it recovers ordinary mixture likelihood.

The lower bound prevents loss-weight starvation; it cannot guarantee
different functions or a large gradient norm. Check effective depth,
floor activity, adjacent distribution TV, prior variation across inputs
and uniform vs learned vs shuffled prior under the same cache. A gate
can learn a constant preference; neither entropy nor more paths proves
useful reasoning. Never feed gold-conditioned q to inference.

## Results (single seed, reused ClimbMix validation)

122,002 scalars, start 3.957147 BPB, 48,000 updates, 98,304,000 targets.
With identical D4 cache the learned prior gave **2.115454** BPB vs
uniform 2.124766 and cyclic rotation across sequences at the same
position 2.132475. This supports input-dependent routing. Fixed D1–5
with each exit's own cache gave 2.283285 / 2.158468 / 2.161845 /
2.227971 / 2.308548. Thus a single exit cannot replace the mixture
without a measured penalty. R83 D3 2.116261 is close; R81 D3 2.110040
remains better. No paired significance test or floor-only ablation.

| Depth | Prior mean | Prior SD | Mean constrained credit | At floor |
|---|---:|---:|---:|---:|
|1|.35856|.13987|.35486|.06125|
|2|.13198|.08104|.13328|.07872|
|3|.11792|.01705|.11854|.07101|
|4|.39154|.17343|.39332|.07315|

Exp(mean posterior entropy) 2.860 measures effective support, not
executed rounds. Adjacent output TV .26684/.16750/.11858 on common
D4 histories indicates distributional separation, not a semantic
division of reasoning steps. Always computes four rounds.

1,219.52 s excluding validation, warm 80,729 targets/s, sampled peak
583 MiB. Guarded preflight passed including independent FP64 projection,
envelope derivative, all gradients, causal normalized prediction, label
intervention and split replay. Reloaded `r85full/exits.npz` SHA-256
`1b58e4359d81df53eb139c30e5a3eba350491e133137b0fc0d7486595dced259`.
