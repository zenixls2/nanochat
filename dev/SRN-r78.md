# R78 protocol: conditional mixture and a two-state filter

The [separation proof](SRN-r78-separation.md) concerns restricted output
families. The [workload bounds](SRN-r78-workloads.md) concern memory and
computation. Neither predicts an optimization win on ClimbMix.

Use frozen experimental conditions, fresh weights and the R77-XW backbone
(width 32, two local/remote reads, tied embeddings). Let h be the last
normalized vector. In the loop arm iterate

    h <- rms(h + 0.125 tanh(h R))

with shared R for the sampled number of rounds (0..16). The two heads
use logits `gate[x mod 16] + (h O_i) E^T` with separately normalized
distributions B_i. The single head has no probability filter. For two
heads define a prefix-dependent stochastic matrix A_t whose two rows
are `[sigmoid(h w_i), 1-sigmoid(h w_i)]`. The independent mixture ties
the rows. The other variant learns them independently. All use only
shifted input, never the target. With a uniform initial row:

    q_t = p_{t-1} A_t
    prediction_t = sum_i q_t[i] B_i
    z_t = prediction_t[y_t]
    p_t = q_t * B[:,y_t] / z_t

Here `*` is pointwise. Define `M_t=A_t diag(B[:,y_t])`. Each interval
is represented by its ordered product up to one positive scalar. A
parallel prefix scan gives each p_t in logarithmic dependent stages.
Use exclusive prefixes to compute z; the normalizing constants dropped
by the scan are never used as likelihoods. This preserves both states,
in exact arithmetic, for an observed history. A gap requires a separate
vector history per distinct prefix; no claim of bounded exact replay for
arbitrary gaps. A serial full-vocabulary implementation supplies the
oracle for probabilities, causality and gradients. With equal output
matrices every arm must reproduce XW initially. Different random gate
weights break symmetry in expert gradients.

Compare each change on 1,024 train batches, including an XW replay.
Select the lowest validation BPB hybrid for full training, clearly label
selection on the reused validation slice. Cap stored scalars at 123,000.
Reduce FFN width from 336 to 335 in both two-head arms if needed. No
checkpoint warm start, teacher, solver, auxiliary labels or CORE tuning.

## Measured on M3

Five fresh 1,024-update runs. Initial BPB 3.95714620 in every case.
Two-output runs used FFN 335, single-output runs 336.

| arm | scalars | BPB | warm tokens/s |
|---|---:|---:|---:|
| vector XW replay |120928|2.597410|325807|
| loop only |121952|2.647454|258386|
| mix, identical transition rows |121792|2.580895|205795|
| recur, distinct rows |121824|2.584570|180520|
| hybrid, distinct rows plus loop |122848|2.626914|164706|

The lowest screen BPB selected `mix`. A separate fresh 48,397-update
run over 99,117,056 targets achieved 2.133079 BPB on 262,007 validation
bytes (XW 2.154175, local d2 GPT 2.207066). Update time 496.06 s,
199,835 warm tokens/s, sampled peak RSS 518.4 MiB. XW was faster at
288.99 s. The final and lowest sampled checkpoints replayed identically,
SHA-256 `14fdd5a4dd9e0717db101b612da30077b629a6537374e785628ac6cb1616eacd`.

The winning mixture recomputes weights from the prefix at each token.
It has neither the extra nonlinear loop nor a posterior carried between
tokens. It uses both normalized heads without pruning. The 64-position
oracle, scan, gradient, suffix and replay checks passed. This architecture
also has a lexical gate; the separation theorem does not rank these
trained models. The screen is not a full-run rejection of recurrence.

Using [the same unofficial CORE protocol](SRN-r77-core.md), `mix`
scored 0.021878 on 22 tasks / 91,037 items including one exact match
(LAMBADA) out of 48,706. The five empty-choice adjustments were unchanged.
This score is an average of baseline-centered task scores, not accuracy.
One seed, reused validation and no near-duplicate guarantee.

The frozen R59 local GPT d2 scored 0.013676 with the same BPE, crop,
window, task boundaries and centered metric (17/48,706 exact, all
operators). Mix won 7, lost 4 and tied 2 of the 13 choice/schema tasks.
CommonsenseQA alone (Mix 492 vs GPT 239 of 1,221) contributed
`253/(1221*0.8*22) = 0.01177` to the mean gap of 0.00820. Omitting
it as a post-hoc sensitivity check reverses the remaining 21-task
mean gap to -0.00374. No causal explanation for the outlier is established.
