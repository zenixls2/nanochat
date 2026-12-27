# R88 — Does a chain edit change the evidence for its endpoint?

[R87](SRN-r87.md) found almost no winner changes after a destination
swap. A fixed winner can hide a shift in relative odds. Measure that shift
at the output and ask whether a simple readout can recover it earlier.
This is a proposal; no new scores are reported here.

## Train on matched interventions

Use the [R87 groups](SRN-r87-contrast.md) on fresh training graphs.
Let `x` and `x′` share a query and differ by the balanced edge swap.
Call their respective targets `a` and `b`. Keep this orientation fixed:
`s(u) = log p(a|u) − log p(b|u)` under the deployed weighted predictor.
For a mixture, mix probabilities before taking logs. Optimize

`mean full-vocabulary target NLL over all four variants + λ softplus(m − [s(x) − s(x′)])`.

The difference cancels any additive name preference shared by the pair.
Its gradient pushes the two prompts in opposite directions. A large
difference can still leave both scores positive, and both sinks can lose
to a source. Keep NLL and report `min(s(x), −s(x′))` alongside the
difference. Compare with `λ=0` using identical examples, updates and
initialization. Choose λ and margin m on development groups only.
Each forward pass sees one prompt; labels and pair membership enter
only the training loss or offline analysis.

## Locate decodable evidence

Freeze the checkpoint. At each depth d collect the normalized last
prompt state `h_d` before the answer. First evaluate the existing head.
Then fit a shared linear vocabulary readout per depth on training states
with ordinary target cross-entropy, fixing regularization on development
graphs. For readout rows `w_a,w_b`, the paired log-odds shift is exactly

`(w_a − w_b)ᵀ [h_d(x) − h_d(x′)]`.

Compare signed shifts and paired correctness against the same measurements
on the native head. Measure absolute drift on disconnected edits, and
check renamed predictions after mapping names back. A large hidden-state
distance alone can reflect changed tokens. A probe advantage suggests
accessible information; it cannot establish that the predictor uses it.
A failed linear probe leaves nonlinear encoding open.

Keep probes out of inference and model scores. Reserve fresh graph groups
and wording for evaluation; keep every variant of a base graph together.
Report strict four-variant accuracy, original/edit joint wins and full-vocabulary
hits by hop count, separating early from final swaps. Bootstrap whole groups
within hop count. Gains confined to final swaps leave local matching plausible.
