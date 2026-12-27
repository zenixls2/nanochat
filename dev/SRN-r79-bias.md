# R79: What does a repeated 239 on CommonsenseQA tell us?

The bundled task has **four** choices, all single letters. Equal totals alone
are ambiguous. The guarded [audit](../scripts/srn_r79_audit.py) resolves this:
Mix chose C on all 1,221 rows, while GPT, XW and YZ chose A on every row.
Gold counts A/B/C/D were 239/255/492/235. All wins were unique. Each
model therefore has 25% balanced accuracy. Mix's .01177 CORE advantage from
this task exceeds its .00820 advantage across all 22 tasks.

Exchanging complete token prefixes while retaining choices left Mix at all C;
BOS alone changed it to all A. Head A and equal mixing chose C throughout,
head B chose D throughout. These interventions isolate decision bias, not its
training origin. Changing each query gold left its rendered inputs unchanged.
Reversing candidate scoring order on the first 32 questions preserved scores
after remapping. All four checkpoint and BPE digests, shifted prediction,
branch replay and guard checks passed. No test for semantic overlap with
pretraining was made. No score correction or benchmark tuning was applied.

## What could cause agreement?

* **Shared preferences for answer text.** `nanochat/core_eval.py:17–32,113–120` renders one query plus one choice at a time, with any demonstrations shared. It removes the longest common token prefix from scoring. `scripts/srn_core.py:226–241` picks the lowest **mean** token negative log likelihood (NLL). Familiar phrases or predictable endings can win regardless of the question. Mean NLL has no fixed short-answer preference: a predictable suffix can dilute an expensive first token. Shared BPE and the 64-slot compact window (`scripts/srn_r77_core.py:89–120`) can reinforce similar rankings; after BOS at most 63 previous text tokens remain.
* **Index effects.** The renderer supplies no explicit candidate index. The seeded shuffle permutes items, not choices. Exact minimum ties favor the first tied candidate. Duplicate encodings, numerical ties or a batching error could therefore merit inspection. A fixed-index predictor would score that index's gold frequency; a frequency of 239 alone would prove nothing. Uneven prediction frequencies can also reflect how the dataset orders answer texts.
* **Boundary effects.** If one continuation is empty, `weighted_rows` backs up one token for every candidate. Adding the same token loss can change rankings through unequal denominators. `empty` counts affected items, not ties. Analyze those items separately.
* **Coincidence or reuse.** `scripts/srn_core.py:287–306` discards individual decisions. `scripts/srn_r77_core.py:178–224` prints aggregates; repeated reports might cite the same checkpoint. Verify arm, checkpoint digest, bundle, tokenizer, task settings and evaluated IDs before treating reports as independent evidence.

## Proposed paired audit

1. Freeze the comparison and diagnostics before accessing held-out results. For each arm retain stable item and candidate IDs, scored lengths, boundary shift, per-choice mean NLL at native precision, winner, exact minimum tie set and runner-up gap. Keep gold separate until decisions are frozen. Require one-to-one alignment and reproduction of original totals, including `empty`.
2. Report the full winner-by-winner table, agreement and chance agreement from the product of empirical winner marginals. Compare within-item choice rankings and centered NLL vectors. Tabulate both right, A only, B only, both wrong with same winner and both wrong with different winners. Equal totals force A only = B only, so McNemar's test cannot establish decision similarity. Report paired item-bootstrap 95% intervals for agreement and accuracy difference; resample duplicate-question groups together. Interpret intervals as item-sampling uncertainty conditional on these checkpoints.
3. Cross-tabulate winner versus gold position. Rotate choices inside the prompt and remap the labels, separately from varying scoring order.
4. To isolate answer-text preferences, compare original rankings with those under several seeded derangements of queries within similar token-length groups, preserving each candidate set and demonstration prefix. Track boundary changes, winner retention and rank correlation. High retention suggests weak query dependence; low retention alone does not demonstrate comprehension. Report results separately for shifted and unshifted rows and by retained query length. Treat perturbations solely as diagnostics, never as CORE results or a basis for tuning on held-out data.

The proposed diagnostics beyond those listed at the top remain untested.
