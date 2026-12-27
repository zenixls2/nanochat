# R84 — what changes with another round?

Proposed diagnostics for the [R83 trajectory](SRN-r83.md). No new runs.
Separate three questions: does the state settle, does the predictive
distribution settle, and can a causal policy identify useful extra work?

## Paired measurements

Freeze the checkpoint, tokenizer, masks and document order. For each
16-token chunk, branch from the same incoming cache, record every exit,
then advance with a declared reference commit (e.g. D3). Repeat on policy
histories to check sensitivity. Keep these local comparisons separate
from fixed-depth and adaptive runs that each advance their own caches.

At each valid prediction row and adjacent pair `d → d+1`, record:

* **State:** `RMS(h[d+1] - h[d]) / max(RMS(h[d]), ε)` on the raw recurrent
  residual, both norms, and cosine distance after the model's readout
  normalization. Flag near-zero norms. Track changes in unblended keys
  and values separately: a stable current read can still change memory.
* **Output:** Jensen–Shannon divergence in bits between full softmaxes
  `p[d]` and `p[d+1]`, top-1 flip rate and entropy change. Use stable
  log probabilities; the mixture for JS is the arithmetic mean of
  probabilities. A flip near a tie may carry very little mass.
* **Utility:** `g = log2 p[d+1](y) - log2 p[d](y)`. Positive favors
  continuing. Report signed mean, positive and negative contributions,
  and fraction improved. For BPB savings divide summed gains by total
  scored bytes over the identical targets. Keep gate prices in bits/token.

Show medians and upper quantiles of movement, a joint state-change vs JS
plot colored by mean gain, and distances to the last exit. Inspect
two-round distances for oscillation. Small consecutive steps can accumulate;
agreement with a finite last exit gives no fixed-point guarantee. Round
inputs can change with the previous chunk's depth-specific KV. Additional
rounds beyond supervision are extrapolation. Large residual motion with
small JS can reflect normalization or directions weakly visible to the
head. Small JS can coexist with large log-loss changes on rare targets.
Neither confidence nor movement establishes correctness.

## What a stopping rule can learn

For a chunk let `L_d` be mean target NLL in bits/token, `c` the price per
extra round, and `J_k = L_k + c(k-d-1)` for the exit `k ≥ d+1` selected
by the downstream policy after continuing once. Continue when
`E[L_d - J_k | F_d] > c`. Fit backwards on reserved calibration data,
using out-of-fold downstream decisions grouped by document. The first
extra round is charged once. A one-step gain misses delayed improvements.

`F_d` includes only already computed features available through the first
shifted input of the chunk, including past commits. A difference from
the previous exit is available after round two; the next difference costs
another round. Full-chunk statistics, difficulty labels, future exits and
targets are offline diagnostics only. BOS gives identical decisions for
identical empty histories. Verify suffix invariance before scoring.

Plot realized continuation gains against predicted gains on reached
chunks, with counts and uncertainty by depth and price. Compare with a
depth-and-position-only predictor. Wide realized gains can have nearly
constant conditional mean: an oracle using targets exaggerates attainable
savings. Sampled training histories may differ from deployed ones, and
the local objective omits future losses caused by the chosen commit.
Roll out actual selected KV with the [same fallback](SRN-r83-stop.md).
Compare against fixed depths and input-independent mixtures of fixed
depths assigned per sequence at matched mean rounds. Also compare measured
latency including gate, readout and synchronization; masked work earns
no speed credit.

## Fair ClimbMix strata

1. Keep weight training, calibration and evaluation disjoint by source
   document before packing. Preserve MATH-500 exclusion. Record shard,
   document and span IDs, BOS/reset handling and byte counts. Treat the
   reused R83 validation slice as exploratory. Lock the policy, prices,
   bins and primary comparison before a fresh held-out evaluation.
2. Define difficulty independently of the compared exits. For example,
   use a separate frozen reference LM's teacher-forced bits/token on
   identical chunks, with tertile boundaries fixed on calibration. Apply
   unchanged to every arm; report ties and actual counts. This measures
   reference surprisal. If no independent model exists, use predeclared
   prefix-only features such as repetition and context length and name
   those strata explicitly. Binning by `L_1` and measuring `L_1-L_4`
   mechanically favors recovery in the high-loss bin.
3. Pair identical chunks across policies. Break out BOS vs later chunks,
   context position, bytes/token and source where available. Show raw and
   common-composition estimates within overlapping strata; flag sparse
   cells. Report chunks, documents, tokens, bytes, depth histogram, mean
   rounds and paired BPB savings per bin and overall. Bootstrap whole
   documents together across arms, grouping linked packed sequences if
   needed. Recompute ratios and hard-minus-easy gain in each replicate.
   Document intervals omit training-seed uncertainty.

Higher depth on surprising text shows allocation. A larger paired gain
there shows sensitivity to extra computation. Evidence for useful routing
requires better full-rollout quality at comparable cost. High surprisal
can reflect names, formatting or unpredictable continuations; none of
these comparisons alone demonstrates reasoning ability.
