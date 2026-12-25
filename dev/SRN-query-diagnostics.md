# R49–53: does a second prefix query help?

The histogram result below motivates [R54's ordered pairs](SRN-requery.md).
For that version replace unigram histograms with directed pair histograms.

Theory and proposed diagnostics only. The [earlier pilot](SRN.md) gave a
single prefix read 6.03% posterior mass with little change in BPB on
removal. Separate three questions: does the model use prefix content,
does the latent site select useful content, and does another selection
improve prediction?

## R49 — Specify the operator

For target `x_t`, include BOS and observations strictly before `t`.
Assume nonnegative keys, simplex rows of Q and V, and normalization
separately for each key:

    Z_t[r]   = sum_{s<t} K[x_s,r]
    H_t[r,j] = sum_{s<t} K[x_s,r] V[x_s,j] / Z_t[r]
    P_t      = Q H_t
    u_0      = predictive site prior
    u_d      = u_0 P_t^d,  d = 0,1,2,3

Require positive BOS keys or specify a fixed simplex fallback for empty
rows. Reset at sequence boundaries; carry sums across internal blocks.
Freeze H during all inner steps. Score once through the same emission
map at every candidate depth, then incorporate the observation. For a
joint controller/site prior apply P separately within each controller.
Depth zero retains the full time recurrence. These formulas describe
pure tied reads; report any restart, intervening transition or depth
mixture separately.

## R50 — Limits and observable signatures

* Grouping the sums by token shows H depends only on the prefix histogram.
  No number of reads recovers order, occurrence identity or arbitrary
  key–next-token bindings. The prior can still encode order. A permutation
  of the distant tokens with prior fixed must preserve predictions up to
  rounding. A full replay can change them.
* For `d>=1`, `u_d=(u_0 Q)(H_t Q)^(d-1) H_t`. After one read each
  controller's conditional site row lies in the convex hull of R value
  summaries; rank is at most R. Subsequent reads can change the mixture
  through a small key-to-key Markov chain. They cannot add new summaries.
  Distinguish this from simply evaluating one unchanged query d times.
* At fixed H, site TV between two priors contracts by at most
  `delta(P)^d`, where `delta(P)=max_{i,k} TV(P[i,:],P[k,:])`.
  A shared stochastic emission cannot increase TV. This bound concerns
  equal controller marginals and equal memory; it says nothing about
  sensitivity to replacing H. If `delta=1`, mixing is not guaranteed.
  Identical Q rows or identical H rows imply `P²=P`. Conversely a large
  change between steps may reflect oscillation without predictive gain.
* With distant and recent key masses A and B, each H row is a mixture
  with distant weight `A/(A+B)`. Replacing distant values at fixed mass
  moves that row by at most this weight in TV. Log mass fractions and
  row changes together: high mass can still average to nearly identical
  summaries. For two memories, the output TV at a common prior is bounded
  by `min(1,d max_r TV(H[r,:],H'[r,:]))` by telescoping.

## R51 — Paired interventions on frozen weights

Preselect held-out final targets with a nonempty distant segment and
31 identical recent input positions between factual and edited examples.
Keep BOS fixed. Derange equal-length distant segments across independent
documents using a fixed seed and no target information. Preserve the
recipient suffix and target. Recompute both numerator and denominator.
Use the same pairs for all arms and depths. Include identity swaps and
within-segment permutations as numerical controls.

Cache the factual prior U and memory H immediately before scoring.
Replay the edited prefix causally to obtain U' and H'. At each depth
record next-token distributions and target losses for:

| Prior | Memory | Interpretation |
|---|---|---|
| U | H | factual |
| U | H' | direct effect of current memory |
| U' | H | effect carried into the prior, including earlier reads |
| U' | H' | full replay |

Hold other readout inputs fixed for isolated edits; if other history
paths exist, include them in the replay state. Hybrid states can be
off-distribution. Report the interaction `L11-L10-L01+L00` alongside
both isolated loss changes. Direct memory edits must have zero effect
at depth zero. For a depth mixture clamp depth before evaluating each
branch and also report the deployed mixture.

## R52 — Localize collapse

Record occupancy-weighted pairwise TV among Q rows, H rows and P rows,
key usage `u_s Q`, step TV `TV(u_s,u_{s+1})`, and corresponding output
TV. Inspect each step and seed. Compare distinct priors under common H
to measure forgetting. Entropy alone misses identical diffuse rows.

* Replace Q rows by their training-occupancy mean, then separately pool
  H rows by training key usage. These preserve a content read while
  removing site selection or key specialization. Compare with retrained
  tied-row controls to distinguish reliance from necessity.
* Keep the first read intact and use a common training-average query
  for later steps. Also stop after one read. Loss relative to intact
  depth two or three tests whether later site conditioning helps.
* If keys collapse, compare fixed distinct positive keys and asymmetric
  initialization. If priors vanish rapidly, compare a fixed restart
  `u_{s+1}=a u_0+(1-a)u_s P` against the same restart with pooled queries.
  Restart retains a direct prior contribution. If a learned depth gate
  starves deeper paths, train fixed depths first and track both gate
  probabilities and posterior responsibilities. Treat each intervention
  as a separate arm; diversity and forced usage are diagnostic only.

## R53 — Decision rule

Match training positions, seeds, optimizer budget, recurrence and emission;
report active parameters, time and peak memory. Compare independently
trained depths 0–3 and frozen truncations of the same checkpoint. Select
depth on validation only. On untouched held-out data report overall BPB
and paired final-target `sum(-log2 p)/sum(target bytes)` on identical
positions with positive aggregate byte count. Report per-seed effects
and paired intervals clustered by independent donor/recipient groups.
Keep donor groups disjoint. Exclude MATH-500 and require integrity
coverage of all new weighted scoring paths before running.

Positive edited-minus-factual BPB supports useful distant content;
output TV alone shows sensitivity. Require a reproducible gain over
depth one and the pooled later-query control before attributing benefit
to repeated selection. To claim improved distant use, also compare the
direct swap penalty against depth one and check factual BPB on the same
subset. A larger penalty alone can arise from worse edited predictions.
