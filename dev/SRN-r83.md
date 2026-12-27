# R83 — supervision and stopping are separate decisions

Use four exits on one shared trajectory, for each 16-token chunk. All
exit predictions see the same committed past. At depth j the previous
chunk provides the blend of its j-th and committed KV, substituting the
committed KV if j exceeds its actual depth. This rule is independent of
whether we will stop now. Older chunks use only the committed KV. For
constant depth d, the last read thus matches R81 at d exactly in real
arithmetic. A shallow exit on a deep history is not a shallow-history run.

Train by minimizing the weighted sum of four token cross-entropies with
weights (.05,.15,.45,.35), keeping all paths differentiable. Randomly
commit 1–4 rounds independently of targets. The sampling policy is a
training approximation, not the deployed policy. For the training tail
reservation, use the first 48000 batches for weights, final 397 for
calibration. Validation is never a stopping input.

For fixed shared history, let L_d be the chunk mean loss in bits per token.
At each d<4 regress L_d minus the realized cost-to-go of continuing on
features of the **first shifted input only**. Stop if predicted gain is
at most the price of one more round. Fit backwards, charging for every
additional round selected. This estimates local optimal stopping; future
chunks may be affected by this commit. Measure complete causal rollouts.
No monotonicity penalty, no labels at inference, no per-example oracle.

See [exit algebra](SRN-r83-exits.md) and [causality](SRN-r83-stop.md).
The policy observes the normalized residual and short-read correction of
row zero, their log mean squares, a chunk index and intercept. For each
price in 0, .001, .005, .01, .02 bits/token/round fit three 68-scalar
ridge regressions (penalty 100, intercept exempt). Estimates are based on
sampled histories. No target loss or later input row is a feature. The
first chunk begins with BOS and necessarily has a common first decision.
At validation, batched scoring masks subsequent rounds; the single-sequence
latency path breaks early and still commits the selected unblended KV.
Latency is eager 64-token prefill including decision synchronization and
output logits, median over 32 sequences after three warmups, not token
generation. Fixed and adaptive modes use the same runner.

## Results

98,304,000 ClimbMix targets, 1,271.0 training seconds, 77,500 warm tok/s,
536.1 MiB sampled RSS. The last 813,056 training tokens supplied 50,816
calibration chunks. Validation: the reused 103,680 tokens, 6,480 chunks.
Frozen D5 (outside supervision): 2.117673 BPB. Controller peak 686.6 MiB.

| Price or fixed depth | Mean rounds | BPB | Median ms |
|---|---:|---:|---:|
| D1 | 1 | 2.122908 | 1.258 |
| D2 | 2 | 2.117594 | 1.862 |
| D3 | 3 | 2.116261 | 2.437 |
| D4 | 4 | 2.116371 | 3.047 |
| 0 | 3.244 | 2.116258 | 5.618 |
| .001 | 3.061 | 2.116245 | 6.213 |
| .005 | 2.022 | 2.117553 | 3.796 |
| .01 | 1.358 | 2.121385 | 3.011 |
| .02 | 1.003 | 2.122855 | 2.375 |

Dynamic stopping did not deliver a practical win. Decisions mostly tracked
price, and host synchronization at each exit outweighed skipped rounds.
The .001 difference vs fixed D3 is tiny, with extra mean compute. Use
fixed D2 for this runner when trading a little quality for latency.
R81 remains best at fixed D3. One seed, no reasoning benchmark.

Guarded `r83full` and `r83policy` passed weighted-only preflight, split
and hash checks, mixed-gradient replay, suffix edits, forced depth parity,
label-independent features, batched vs actual early exit and reload.
