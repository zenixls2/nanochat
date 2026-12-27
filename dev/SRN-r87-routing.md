# R87: can the frozen R85 trajectory predict where to move probability?

This is a theory proposal. [R86](SRN-r86.md) rules out closing the recorded
R81 gap by a common stochastic remap of the four old gate probabilities
on the reused slice. It leaves open whether the *same four predictions*
can do better when the router sees how they were produced.

## Information available before prediction

At position t consume the shifted input through t and predict the next
token y. Freeze R85 in inference mode, execute all four loops, retain the
same D4 LastKV history and commit D4 regardless of the readout. Let u_d
be the normalized state presented to the shared readout and p_d its full
vocabulary distribution. Every quantity below is local to this position
and its causal prefix. Depth differences are finite differences across
loops, never differences against the next token's state.

* Keep u_1 and the original pre-floor gate logits. For d=2,3,4 retain
  signed velocities `v_d = u_d − u_{d−1}` and for d=3,4 accelerations
  `v_d − v_{d−1}`. Include RMS step size and consecutive step cosines
  (zero for a zero step). Small steps, reversal and persistent drift can
  then receive distinct weights.
* At each transition retain `TV_d = ||p_d − p_{d−1}||₁/2`, entropy
  change and the signed change in mass of the **previous** top token
  `i = argmax_j p_{d−1}(j)`, using deterministic tie breaking. Also keep
  the initial entropy and top-two probability gap. These summarize whether
  state motion changes the prediction and in which direction confidence
  moves. Neither stability nor confidence identifies correctness.

For a linear logit head W, the logit step is `W v_d`; a constant shift
across vocabulary leaves p unchanged. Thus large state movement can be
invisible to the output. Conversely, near a decision boundary even small
TV can change the winner. The full signed velocity sequence plus u_1
reconstructs every u_d. Accelerations and output summaries add no
information to that sequence under a fixed deterministic head. They can
make useful functions easier for a restricted router to represent.

Use a residual gate with old logits l and trainable correction h:

    π(x) = .05 1 + .80 softmax(l + h(x))
    N(j) = Σ_d π_d(x) p_d(j).

Zero correction reproduces R85. Fit only the correction by ordinary
mixture NLL on reserved training examples. Estimate feature scaling there
only. No target probability, posterior credit, label-derived exit choice,
future position, sequence-wide normalization or answer metadata enters x.
All four outputs are needed before sampling; charge their projections,
normalization and router cost. This offers no early-exit saving.

## Sufficient gain including the full gate

Let b be the original floored gate, M its mixture, and interpolate to π
with one locked coefficient `s ∈ [0,1]`. On identical shifted histories
define, for scoring only,

    z = (π − b)·p(y) / M(y),   μ = mean z,   V = mean z²,
    G(s) = mean log(1 + s z).

Here `p(y)` stacks the four target probabilities. Both gates have entries
in [.05,.85], so `1+z` is an average of `π_d/b_d` weighted by
`b_d p_d(y)/M(y)` and lies in `[1/17,17]`. Put `a=16/17`. Then

    s μ − C(s) V ≤ G(s) ≤ s μ,
    C(s) = [−log(1−s a) − s a] / a².

Indeed `u − log(1+u) = u² ∫₀¹ r/(1+r u) dr`. The integral decreases
with u, so substituting the worst allowed `u=−s a` bounds the remainder
even at s=1. The upper bound follows from the tangent at zero. For
positive μ and V the lower bound peaks at `min(1, μ/(V+a μ))` by
differentiation. If μ≤0 no point on this segment improves log score;
if V=0 the segment is flat. Choose s on calibration only. The bound
requires the stated floors; recompute the ratio limit if they change.

For T targets and B bytes a sufficient condition to beat comparator C is

    s μ − C(s) V > (BPB_M − BPB_comparator) B ln(2) / T.

On R86's reused slice the right side against R81 is about .009484
nats/token. Recompute it on any fresh split. A failed lower bound is
inconclusive; report the actual paired log gain. These are empirical
inequalities, not confidence bounds or guarantees of answer accuracy.

## What an improvement would establish

For an infinitesimal transfer from exit i to j of an input-dependent
amount w(x), the initial gain slope is
`E[w(x) E[(p_j(y)−p_i(y))/M(y) | x]]` for a feasible direction.
Movement helps when it predicts the **signed relative advantage**.
Large disagreement alone need not help. If the true next-token law
given the router features and exits equals M, every such slope vanishes
and expected gain is `−E KL(M || N)` at full replacement.

Separate three comparisons on the same examples:

1. **Reallocation capacity.** Compare original R85, the R86 remap and a
   flexible correction using only old logits. A win here can come from
   nonlinear calibration of information already in the gate.
2. **Router features.** Compare u_1 alone (with old logits), then add
   signed state differences, output movement separately, and both.
   Match trainable parameter budget, optimization effort, calibration
   data and selection opportunities; include a raw four-state control.
   With linear corrections raw states and first differences span the
   same functions, so differences can reflect conditioning or penalties.
   Gains over the matched first-state control support useful trajectory
   features for this router family. Every frozen gain still comes solely
   from reallocating mass within the original floored convex hull.
3. **Changed exit predictions.** Only a separate backbone/readout
   intervention can demonstrate improved exits. Compare old and new
   exit tables under the same stored gate weights on identical prefixes
   and controlled cache inputs. Cross both tables with both stored gates;
   report the interaction (difference of gate gains across tables).
   A changed cache needs its own comparison. Failure of a fitted router
   alone cannot establish that better exits are necessary.

Lock all choices before held-out evaluation. Keep the reused shard
exploratory, preserve split isolation and MATH-500 exclusion, and require
integrity coverage of the new path before scoring. Report paired gains
with uncertainty clustered by independent document or task group. For
reasoning claims separately use R86's group repairs and regressions;
better average log score can leave every answer unchanged.
