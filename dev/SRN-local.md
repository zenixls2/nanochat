# R70: local scale and zero exposure

For frozen posterior counts N and model counts M, the GIS minorizer
for an increment d is sum N*d - M*expm1(L*d)/L. Adding any frozen
nonnegative pseudo-count a to both N and M subtracts
a*(expm1(L*d)/L-d) >= 0 from the bound and preserves tangency.
Take d=eta*log((N+a)/(M+a))/L, 0<eta<=1. Each coordinate moves
toward the bound maximizer. Centering and clipping as in R68G are
safe for this argument if the initial centered logits are feasible.

Let C=sum M per row, H be discounted past exposure before insertion.
Approximate historical predicted counts by H M/C, **not** by normalized
gate weights. Choose a=epsilon+M min(1,H/C); skip zero-exposure rows.
The cap limits additional damping to at most a factor two in the
small-score limit. H <- .99 H + C after use (discount past H before
computing the ratio). This is a trust heuristic, not an exact historical
Fisher or old-score reconstruction. For small N-M, d is approximately
eta*(N-M)/(L*(M+a)). Locally the denominator scales with the token,
unlike the worst-case row curvature. For pi,T,S,Q,V and acceptance
freeze unobserved rows or Bernoulli cells before smoothing.

Pilot: R69 batch control; freeze only; then single outer step; then
also restore uniform training depths 0..16 and inference P^16; then
increase emission/gate GIS step to 1 and lower epsilon to .001 (key
uses a separate decaying step); finally add local protection. No
moving average of count tensors. Same 512 batches, same validation.
Record RMS log changes for observed vs absent coordinates at selected
steps. Select the best repaired arm only if it beats the control.
Any subsequent full run on this validation slice is exploratory.

## Paired start and pilot

Before training, compare all 122,720 initial scalars with the R59 constructor
bit-for-bit and require zero history. SHA256 of sorted name bytes followed
by each tensor's bytes: `86b804a44db3887dc502ab77cf72a69612f41ddcf76f4ec1dde037f70221f87c`.
Reusing the same 16-read single-outer-step evaluator gives 3.983457935 BPB
(R59 sequential: 3.983458006). Native initial scores differ by depth:
both geometric 3.981072419, inner geometric only 3.981333513.
Training stream and BPE hashes match R59; validation is 262,007 bytes.
The comparison applies to SRN arms only, not GPT initialization.

| cumulative repair | common 256 | common 512 | native 512 |
|---|---:|---:|---:|
| R69 control | 3.228477 | 3.179236 | 3.194884 |
| freeze unexposed | 3.202674 | 3.149145 | 3.184384 |
| single outer | 3.202836 | 3.149362 | 3.183799 |
| deep | 3.212585 | 3.145324 | 3.145324 |
| scale | 3.813563 | 3.895961 | 3.895961 |
| local | 3.345619 | 3.321415 | 3.321415 |

At 512 steps the biggest improvement came from retaining unobserved
rows/cells. Single outer was nearly neutral. Scale changes both epsilon
and step size; its centered gate log-step RMS on positive-count cells at
step 512 was 1.0915 vs .01078 for deep. Local reduced this to .5318.
The capped historical penalty improves scale but does not beat deep.
Selected deep from scratch for the full run. This uses no R59 count EMA.
Fresh weights-only gate, synthetic controls, split and disk replay passed.
One seed; sampled pilot peak 533.3 MiB. No claims about general reasoning.

## Full first shard, deep

Fresh guard, R59 initial equality, split hashes and independent reload
passed. Same starting BPB as the pilot. 99,117,056 targets, 665.2 s
in training updates, 529.7 MiB sampled peak worker RSS. BPB at steps
1,024 / 8,192 / 24,576 / 40,960 / 48,397 was 3.089068 / 2.978972 /
2.966334 / 2.992786 / 2.997012. The lowest logged point at 24,576
was overwritten; the retained checkpoint is the final one, SHA256
`5daa766f08e556ff454638e1c31b5b8de4f3616cf7e7624f003276d2ecfcd7ed`.
Prefix swaps added .000822 bits/token, TV .017499. The combined changes
recover .128150 BPB versus native R68G base but remain .226241 behind
R59. Late drift persists. This comparison does not isolate its cause.
