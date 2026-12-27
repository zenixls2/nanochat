# R80-H: Does the prediction follow the answer when it moves?

Theory only. The [R79 audit](SRN-r79-bias.md) found four letter continuations
on 1,221 bundled CommonsenseQA items. Mix always chose C; GPT, XW and YZ
always chose A. The gold counts (239, 255, 492, 235) explain their different
raw accuracies. R79's reversed scoring order checks batching. It leaves the
displayed answers in place, so it cannot test whether predictions follow them.

## Intervention

Freeze the R79 bundle, shuffle, metadata, tokenizer, checkpoints and arms.
Use the actual four labels A–D (indices 0–3); ignore the fifth histogram
padding bin in `scripts/srn_r79_audit.py`. Before scoring, verify the choice
tuple and establish a lossless parse of the displayed options in `query`.
This format is an assumption to verify. Stop if the mapping is ambiguous,
an option refers to another by position, or reconstruction fails. Never infer
the mapping from gold or silently drop failures.

For each item i, make four independent copies from the original. In copy r,
move the entire answer text from slot j to slot `(j+r) mod 4`. For example,
`[w,x,y,z]` becomes `[z,w,x,y]` at r=1. Keep label markers, separators,
stem, answer cue and the **continuation list** A–D fixed. Preserve the same
demonstrations by replacing only the current query at its original index in
`scripts/srn_core.py::render`; never rotate the reference pool. Require
byte-identical reconstruction and identical rendered tokens at r=0, inverse
rotation recovery, and unchanged inputs under query-gold substitution.

Re-tokenize each complete variant. Use `scripts/srn_r77_core.py::Compact.score`
and R79's mean continuation NLL (`v[:,0].mean()`), with finite, nonempty
scores and first minimum in canonical order. Log lengths, ties, runner-up
gaps and winning slot `p_ir`. For each scored token the compact window sees
at most 63 preceding text tokens plus BOS. Record which option spans and stem
survive, and how often rotations yield identical effective inputs. Report
full-visibility and truncated cases separately alongside the full tally:
movement can change what the model sees. Freeze predictions before joining
query gold. Require identity replay of the R79 decisions.

## Balanced endpoint

Let `g_i` index the original correct text. Only at tally time compute
`g_ir = (g_i+r) mod 4` and map predictions back to original text indices
`q_ir = (p_ir-r) mod 4`. The primary metric is

```
h_i = sum_r 1[q_ir == g_i] / 4
B   = sum_i h_i / N
```

Every item contributes exactly once to each displayed gold letter. Thus B
also equals macro recall over rotated gold letters, each with denominator N.
Any predictor constant across rotations of each item earns exactly 25%,
even if its preferred letter varies by item. Perfect tracking of the correct
text earns 100%. For comparison, report original macro recall (average of
the four original per-letter recalls) and raw identity accuracy separately.
Original macro recall alone cannot measure tracking.

Report the distribution of `4*h_i`, fraction with all four `q_ir` identical,
fraction with all four `p_ir` identical, and the rotated confusion matrix.
Consistently following a distractor yields stable text and zero credit.
Compare frozen arms by paired differences in B with 95% bootstrap intervals
resampling original questions together with all rotations and arms; cluster
duplicate questions. Four rotations are dependent and preserve cyclic
neighbors. Above-chance performance can reflect text preferences or visibility
effects; it does not establish reasoning.

This is a diagnostic on reused data, outside official CORE. No calibration,
model selection or training on these outcomes. Any future run requires
extended integrity coverage for this transformation and scorer, followed by
the guarded workflow. No runs or probes were performed for this proposal.
