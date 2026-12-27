# R90: where does radius matter?

Proposed frozen-checkpoint controls. At each named vector input write
`x = r u`, with `r = RMS(x)` over the features consumed together.
Keep zero vectors zero. Replace only that consumer's input by `c u`,
where `c` is a fixed training-split reference RMS per site, round and
head or branch. Record the convention for epsilon and learned gains.
Use the original tensor for the baseline and check that restoring `r`
recovers its logits and cache. A unit clamp alone also changes scale.

## Cross the interventions

Run all 16 combinations of retaining or clamping radius at Q, K,
short-corrected fusion input and recurrent fusion input. Compare each
single clamp to intact, then report joint effects minus the sum of
single effects with the other sites intact.

- For attention, operate on the actual per-head score operands before
  the dot product. Keep positional biases, masks and V unchanged.
  Q radius scales a row's content scores; K radius scales a column.
  Check a fixed content-score multiplier calibrated on training data
  to distinguish a global scale shift from token-dependent weighting.
- For fusion, replay identical states, branch masses and depth weights.
  Change each branch vector before depth weighting, recomputing both
  the linear sum and pair products. A common factor scales those terms
  linearly and quadratically. Keep projections, token gates and final
  marginalization fixed. If normalization already removed radius,
  report the null control; injecting upstream RMS is a separate model.

## Scope and pairing

Inventory every producer and consumer, including stem, short, dynamic
and immutable reads, cached keys and LastKV commits. Mark exclusions.
For a local replay freeze history; for a rollout rebuild each arm's
cache from the same reset and apply the K rule exactly once per key.
Residuals, values, gates and earlier chunks may still carry scale.
Claims apply only to the sites covered. A rollout includes downstream
state changes; it cannot identify a direct readout effect alone.

Pair D4 runs by checkpoint, document, prefix, chunk boundary and target
mask. Report change in total bits divided by common bytes, with paired
document bootstrap intervals. For graph prompts pair by underlying
graph across edits and wordings; report strict successes, gains and
losses, resampling whole graphs. Label reused slices exploratory.
Freeze choices before held-out scoring. Matched-seed retraining answers
a separate question about adaptation.
