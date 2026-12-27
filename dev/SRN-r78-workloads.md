# R78: workload bounds and what R77 can establish

These are conditional predictions for idealized workloads. Logs are base
two except `ln`. Each bound specifies which information reaches the decoder.

## T01 — Cost of forgetting

Let `S` be the retained suffix, `R` the omitted prefix and `Y` the next
token. The best achievable expected log-loss reduction from restoring `R`
is `H(Y|S) − H(Y|S,R) = I(Y;R|S)`, by the conditional entropy chain rule.
For learned predictors add the suffix model's expected conditional KL
error and subtract the full model's. Thus even the sign can change.
Swapping prefixes can also create inputs outside the training distribution.

## T04 — State tracking

For independent fair bits use a one-hot row over even/odd, with identity
on zero and a swap on one. Induction gives exact parity in one bit.
Given only a strict suffix, the unseen parity is fair, hence expected
optimal loss is one bit. This does not rule out full attention.

## T05 — Memory for random access

Write `n` independent uniform `q`-ary symbols into a summary `M` of at
most `B` bits. Only then reveal an independent uniform index `J`. With
no other access to the writes, mean query log loss is at least
`H(X_J|M,J) = Σ_i H(X_i|M)/n ≥ H(X|M)/n ≥ log q − B/n`.
For error probability `e`, Fano gives
`B ≥ n(log q − h₂(e) − e log(q−1))`, where `h₂` is binary entropy.
Count all accessible caches and recurrent state. An 80-site probability
vector can encode many more than `log 80` bits; that cap applies to a
single sampled site.

## T07 — Binding a key to a value

Randomly permute `n` distinct values among `n` known keys. A summary
invariant to reassigning values retains both inventories but leaves each
queried value uniform: accuracy `1/n`, optimal loss `log n`. Exact recovery
for every key from one summary requires at least `ceil(log(n!))` bits by
injectivity. A sufficient single-read condition for one-hot values:
if the correct score exceeds every distractor by `γ`, softmax assigns it
at least `1/(1+(n−1)2^(−γ))` mass in base-two logits. This assumes the
model already computes the matching scores.

## T06 — Loop depth

For a fresh linked list with a known head, allow one adaptive successor
query per round. Following `k` links takes `k` rounds in the worst case
on a sufficiently large domain: an adversary can always return a fresh
node at the frontier, leaving two possible completions after fewer rounds.
Parallel access to the entire successor table changes the bound:
`f^(2m)(i) = f^m(f^m(i))` doubles reach each round with one lookup per
node and a fresh table. Neither access model follows from a depth flag.
In R77 XW the vector block count saturates at two; repeated latent
transport in YZ need not implement a successor lookup.

## T09 — Sample efficiency

For a finite, prespecified class of `K` predictors and `m` independent
episodes with losses in `[0,L]`, Hoeffding plus a union bound gives
uniform error at most `L sqrt(ln(2K/δ)/(2m))` with probability `1−δ`.
Empirical minimization costs at most twice this in excess population
loss over the best class member. Log loss needs a probability floor or
clipping; the guarantee then concerns that modified score. Sharing a rule
across positions can reduce `K` but increase approximation error. Overlapping
tokens cannot simply be counted as independent episodes.

## Reading the R77 results

[XW's 2.154175 versus YZ's 2.263268 validation BPB](SRN-r77.md) favors
XW on that slice. YZ's larger remote-swap penalty measures sensitivity.
The [CORE](SRN-r77-core.md) rolling reset discards everything before
the last 63 ordinary tokens; a fresh independent binding entirely outside
that window is unrecoverable. The small centered-score advantage for YZ
cannot isolate the filter: width and memory settings changed too.

To distinguish mechanisms, independently vary write count, distance and
link count; resample bindings per episode, keep the query suffix fixed
across paired reassignments, and separate in-window from cropped cases.
Compare learning curves at matched independent episode counts and report
compute separately. Reserve fresh episodes and seeds for confirmation.
No new measurements are reported here.
