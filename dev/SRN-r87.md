# R87 — What can a better router recover?

We froze R81 and R85. The [routing proposal](SRN-r87-routing.md)
and [contrast design](SRN-r87-contrast.md) describe additional options.
The executable scope below is narrower. See `scripts/srn_r87.py`.

## Language modelling

Keep the R85 four-exit shared trajectory, including D4 LastKV commits.
Before seeing each target measure mean squared first and second differences
of normalized hidden states across depth and mean consecutive output TV.
Split each scalar at its training median. Within each cell fit one stochastic
4×4 remap of the pre-floor prior (32 Frank–Wolfe iterations, 0.05 floor).
Use only the 397 reserved ClimbMix training batches, reload the maps, then
score the reused 103,680 validation tokens (262,007 bytes). No cache changes.

| Partition | calibrated BPB | lower bound, floor .05 | lower bound, no floor |
|---|---:|---:|---:|
| constant |2.115309|2.115254|2.114820|
| state motion |2.115336|2.114232|2.113446|
| output TV |2.115334|2.115227|2.114737|
| both |2.115337|2.113561|2.112593|

For cell c let G be the gradient of its **sum** log likelihood at map R.
The supporting plane caps its possible gain by
`e sum(G) + (1−4e) sum_i max_j Gij − <R,G>` at floor e.
Sum over cells before conversion to BPB. The validation gradients here
bound the class; they never update the router. Even the unrestricted-floor
eight-cell bound exceeds R81 D3 (2.110040). This covers these fixed
partitions, not arbitrary trajectory functions. Raw R85: 2.115454.

## Counterfactual screen

512 generated base graphs, seed 87001, 128 per hop count. Two disjoint
chains of equal length plus a disconnected fact, shuffled `A>B;` facts
and a short English query. Variants: original, disjoint renaming, unrelated
destination edit, swap the destinations at one matched step of both chains.
External choices comprise both sources and sinks; rotate order across groups.
No truncation; verify all four single-token continuations at the actual
boundary. A sink-only guesser has a shortcut. No graph training, no
template diversity or evidence of instruction following expected.

| frozen predictor | four-choice correct /2048 | original→edit winner changes /512 |
|---|---:|---:|
| R81 D3 |506|0|
| R81 D4 |494|1|
| R85 |514|0|
| R87 both |514|0|

All scored zero full-vocabulary hits, zero original+edit pairs and zero
strict groups at every k. No repairs or regressions. The paired bootstrap
degenerates to zero here; this cannot establish population equivalence.

**Post-score feasibility diagnostic.** Let m[d,j] be the correct minus
rival j probability gap at simplex vertex `e·1+(1−4e)·unit_d`. If
`max_d min_j m[d,j]>0` a vertex witnesses feasibility. If
`min_j max_d m[d,j]≤0` one rival blocks every mixture by linearity.
Allow separate weights even per variant. The two tests bracket item
feasibility at 621–625 without floors, 603–606 with the floor. At group
level bounds coincide: **5/512** (1,0,3,1) and **4/512** (0,0,3,1)
respectively. These are ceilings using labels after scoring, never
predictions. They apply only to the stored FP32 R85 exit distributions
on these prompts. Changing trajectory, training examples, readout, or
cache invalidates the ceiling.

Both guarded jobs passed weights-only and path-specific checks including
checkpoint/BPE digests, future and target interventions, mixture replay
and synthetic bound cases in the follow-up. Sampled RSS 1270.5 / 506.6 MiB.
Router archive SHA-256 `44545af528dca1be1a9c50339593a74bf89d887484f11e714ea0a4436d9b1dc2`.
