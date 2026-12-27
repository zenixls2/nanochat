# R87: directed-chain contrast design

Use frozen ClimbMix checkpoints and fresh synthetic English prompts. Compare
R81 final readout with R85's prior-weighted probability mixture at four
rounds each. Reset history per prompt. Freeze templates, sample counts,
seeds and exclusions on disjoint development graphs before scoring.

## Make the edit informative

For each k = 1…4, build two disjoint directed paths of k edges. Shuffle
English facts (“Ada follows Ben.”); ask for the endpoint after exactly k
forward steps from one source. Sample the source symmetrically. Include
both endpoints and two other mentioned entities as the four candidates.
Balance correct slots and names within k. Check single-token names at
the actual answer boundary with the checkpoint tokenizer. Reserve one
of 64 tokens for the answer; reject the entire group on overflow, report
rejection rates, and never truncate.

* **Original:** verify a unique answer and shortest directed distance k.
* **Rename:** apply a bijection everywhere, preserving candidate roles.
* **Irrelevant:** replace a disconnected filler fact with another of equal
  token length. Keep the query, choices and relevant fact positions fixed.
* **Edit:** swap the destinations of the two paths' edges at the same
  uniformly sampled step. This changes one required fact and one balancing
  fact, preserves name counts and degrees, and flips the answer without
  changing choices. Verify both paths again. Report early versus final
  edits: a final-edge edit alone can reward local matching.

Hold out graph families and wording together across splits. Check that
all four depths fit before freezing the design. If choices are scored
externally, omit their list consistently and balance candidate order in
the scorer. Distinguish four-way chance (25% per item) from the 50%
available to a guesser that identifies the two sinks.

## Decision and uncertainty

Use [R86](SRN-r86.md) strict all-four accuracy, ties failing, with equal
weight per k. Primary contrast: R85 minus R81. Report paired repairs,
regressions and a 95% paired bootstrap interval resampling independent
base graphs within k, keeping variants, order rotations and models
together. If a graph spans depths, resample it once across depths.
Intervals condition on checkpoints and templates. Report training-seed
variation separately. Treat per-k comparisons as exploratory; with few
discordances show exact paired binomial tests and counts. Never infer
group chance by multiplying item rates without an independence model.

## Diagnose apparent gains

Report original accuracy, rename and filler failures given original
success, and correct edit flips given original success, with denominators.
Repeat with shuffled fact order and reversed query source across the two
paths. Compare R85's uniform mixture and final readout on identical cached
states to isolate allocation. Track full-vocabulary top-1 and total
candidate mass alongside four-way accuracy. A gain confined to candidate
ranking supports a narrower claim than improved free prediction.
Keep graph checks outside inference; require integrity coverage of the
new data and scoring paths before collecting results.
