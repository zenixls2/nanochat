# R97 held-out binding and retrieval

Proposed protocol for [R97](SRN-r97-joint.md). No results. Before running,
review and extend the guarded integrity suite to cover the generator, splits,
training, cache, inference and scorer. Stop on missing coverage or failure.
Use the one-worker guard for every run; exclude MATH-500.

## Freeze the experiment

Predeclare training seeds, checkpoints, context lengths, distance bins, group
counts, primary comparison and selection rule. Use development data to select
the cache arm. Freeze before opening a fresh test manifest. Keep entire graph
families and their variants together; reject repeated labeled fact sets and
queries across splits regardless of fact order. Chain topology is shared by
design; use separate symbol pools for a stronger rename holdout if supported
by the tokenizer. Reserve unseen templates separately
to measure format transfer. Keep R87's published seed 87001 for development.
Report frozen LM transfer separately from any task-trained experiment; in the
latter train all arms on the same disjoint examples, with targets only in loss.

## Matched groups

* Adapt `scripts/srn_r87.py:graphs`: two disjoint equal-length chains, shuffled
  facts, an unrelated edge and a fixed start query. For each depth 1–4 generate
  original, bijective rename, irrelevant-edge edit and a swap of successors at
  the same random depth on both chains. Only the swap changes the correct
  endpoint in canonical coordinates. Balance queried chain, label frequencies,
  fact order and candidate slots. Keep both endpoints and both starts as
  external choices. Report endpoint-only discrimination too: eliminating the
  starts leaves a two-way decision.
* Use depth one as direct key–value retrieval. Vary distractor count and
  distance independently where feasible. Place decisive facts locally, one
  chunk back and several chunks back in a longer context. Match token offsets,
  filler and query across original/swap; for historical trials put both edited
  facts in completed chunks and keep the entire subsequent suffix identical.
  Record actual token distances and chunk boundaries. Reset cache per prompt.
* Compare full history, recent blending, strict entry, exit and recoverable
  exit with separate training and matched backbone, readout, data and budget.
  Then compare no belief, readout-only, product and joint feedback on the
  selected cache. For a separate interaction control, vary `c` at fixed
  marginals within the feasible interval, comparing trained interaction with
  its removal. Graph edits alone do not establish use of latent correlation.

## Score frozen predictions

Verify distinct single-token choices and exact prefix stability when appending
each choice. Gather the normalized full-vocabulary next-token law at the last
prompt token under the model's shift convention, before padding or answer.
Only learned predictions count. Keep options, graph metadata and gold outside
inference. No fitted router, oracle component selection or simplex bounds.

Primary: fraction of groups with **all four** unique correct choice maxima,
macro-averaged over preregistered depth/distance cells. Count ties as misses.
Also report item accuracy, original **and** swap correct, rename and irrelevant
edit consistency after mapping back, and full-vocabulary top-1 and gold NLL.
For full-vocabulary hits compare against `opts[row, gold[row]]`; R87's
`evaluate` compares token IDs directly to choice indices. Report choice mass
and the change in log odds of the new endpoint versus the old after swapping.
A changed argmax alone can be wrong on both prompts.

Show denominators, per-seed results, paired group repairs/regressions and 95%
paired bootstrap intervals for arm differences, resampling whole independent
families within strata with identical draws across arms. Fixed-seed intervals
describe prompt uncertainty only. Include BPB by chunk, active parameters,
training cost and historical cache bytes separately from working memory.
Success supports retrieval under these formats and distances; it cannot prove
lossless cache recovery, a particular reasoning mechanism or generalization
to arbitrary graphs. Poor transfer may reflect unfamiliar prompt syntax.
