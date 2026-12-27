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
