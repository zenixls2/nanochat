# R89: preserve causal stem evidence across loop iterations

For every shifted position cache the first loop's input K,V once, after
the causal stem. The stem only consults current and earlier stem inputs,
but R88's previous-chunk blend can include deeper states. Thus this cache
is immutable **within** a chunk's reasoning loop, not independent of all
earlier cache decisions. Preserve the original LastKV path. At d>1 use
the new query against both memories, with the same positional biases,
and interpolate their reads by sigmoid(b). Batch by concatenating heads
in the batch axis before projection. Keep the original short read as well.

For update F use `h + sigmoid(c) (F(h,M) - h)` after round one.
At fixed evidence the direct Jacobian is I + s(J_F-I); its singular
values lie in [max(0,1-s||J_F-I||),1+s||J_F-I||]. This is a conditional
bound, not an invertibility guarantee. With input perturbations include
the evidence derivative. RMSNorm also suppresses radial motion, so compare
raw and normalized distances before attributing contraction to reasoning.

Start b=-1, c=0. Same R88 initialization plus two learned scalar logits.
Compare trained, disabled immutable read, and undamped late update under
identical D4 cache policy, not independently retrained ablations.

The immutable branch is implemented by batching the two reads, reusing
the learned projection **after** interpolation. Both paths pay attention
cost. Exact gradient comparisons against separate reads are mandatory.
The R88 limit turns off the anchor and sets the residual step to one.

Predeclared diagnostics: last position of each 16-input chunk, eight
seeded random sequences, local 32×32 finite differences with two step
sizes and reconstruction checks. Hold earlier tokens and stored evidence
fixed; recompute current Q/K/V. This is a conditional diagonal block,
not a sequence Jacobian. Report raw and RMS-normalized edit responses
on the R87 prompts and read each round through the existing projections
with D4 history. Simulate the first adjacent TV below .01 or .05,
falling back to D4. This does not skip physical computation and the
single-round readouts were not independently supervised.
See [derivative analysis](SRN-r89-jacobian.md) and
[persistence and controls](SRN-r89-memory.md).

## Completed experiments

48,000 updates, 98,304,000 labels, initial 3.957146 BPB, 879.68 s,
112,010 warm targets/s, 485.4 MiB sampled RSS. Frozen SHA-256
`eb67131ff1741c3a3cf37f45a3dd86249f97d708b5badc339e4c91691eaef584`.
Final evidence weight .99999994 and residual step .99999869, reversing
the early preference for damping. BPB 2.111192; disabling evidence
2.128117; undamped 2.111192. R88 2.117552, R85 2.115454, R81 D3
2.110040 on the reused slice, with R81 trained slightly longer.
`mode="fixed"` skips late dynamic attention, keeping LastKV commits.
Alternating 16×64 synchronized forward batches, full vocabulary:
4.093 → 3.736 ms median; 2.11119222 → 2.11119223. This is an
approximation specific to saturated weights, disabled by default.

`scripts/srn_r89_audit.py`: R88/R89 one-hop language-only raw edit
RMS grew 26.28→75.99 / 5.40→35.37; normalized RMS fell
.002855→.001296 / .000574→.000552. Better relative retention need
not imply a stronger final signal. R89 conditional singular value
medians (smallest, middle, largest) across 32 blocks per round:
( .032,1.239,11.98 ), (.322,.985,5.61), (.388,.982,2.50),
(.564,.986,1.80). Neither uniform contraction nor isometry.
The original single-row reconstruction failed tolerance; preserve
the full chunk and batched read arithmetic. A compiled diagnostic
process exited abnormally; the eager rerun passed reconstruction and
step-size checks. D1–4 and fusion hits 491/472/481/480/463 out of
2048; strict groups all zero. Both simulated TV cutoffs used D4
throughout. No adaptive speed gain.

`scripts/srn_r89_compare.py`, identical R88 graph training and splits:

| wording / model | items /2048 | pairs /512 | strict /512 | vocab hits /2048 | vocab strict /512 |
|---|---:|---:|---:|---:|---:|
| original / base |463|0|0|0|0|
| original / NLL |766|18|8|381|1|
| original / paired |748|13|6|360|1|
| transfer / base |536|1|1|0|0|
| transfer / NLL |755|14|5|324|1|
| transfer / paired |755|13|3|298|0|

Higher NLL item counts than R88 but fewer strict groups on both
wordings. No reliable composition or contrast-loss gain. Diagnostic
and follow-up guarded runs passed at 524.9 and 506.2 MiB sampled RSS.
Post-fit corpus scores, longer chains and actual skipped-loop speed
are unmeasured. These task fits retain R88's paired objective; they
do not directly supervise hidden-state sensitivity.
