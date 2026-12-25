# SRN: categorical emission before scaling

This experiment targets the **base** LM. No pretrained weights, sphere,
answer programs, neural readout, diffusion or SFT. The reference is
`dev/LEADERBOARD.md` at 92d63d4: full CORE > 0.256525 on 8 H100s,
training iterations timed separately, report validation BPB as well.
Run 6 averaged 0.262634 in 99 minutes. Local BPB cannot establish eligibility.

## R55: train each depth directly

[Depth-conditioned EM, entropy calibration and ablations](SRN-depth.md).
`--loop depth` reduced depth-zero mass from 99.79% to 21.13%, but
validation BPB regressed to 2.975366. Preserve R54 as a separate control.

## R46–54: repeated reads on ordered prefix pairs

[EM derivation](SRN-query-em.md) · [diagnostic design](SRN-query-diagnostics.md)
· [ordered variant and update](SRN-requery.md)

```bash
MODEL=srn-mac bash runs/speedrun.sh --data "$WIKI" --output "$OUT" \
  --bpe --steps 1024 --emission both --loop query
python -m scripts.srn_core "$OUT" "$BUNDLE" --query --tasks 1 2
```

Same R15 training positions, split and 96 sites. Four learned routes,
learned depth per incoming site, strictly causal shifted key/value pairs.
The depth prior starts at 94/3/2/1 percent. The online update includes
a pseudocount of 0.1 per site in these proportions. Keys use the
current batch ratio, exponent `0.5/(1+step)^0.25`. All SRN updates
use expected counts or GIS. No GPT weights cross into the SRN.

| model | weights | train seconds | validation BPB |
|---|---:|---:|---:|
| R54 | 288,064 | 15.09 | 2.758430 |
| paired CPU GPT | 122,922 | 15.32 | 2.346138 |

One run on M3, 2,097,152 training positions, 65,405 validation bytes.
The SRN improves on R45 memory (2.981661) but trails R15 (2.733848).
Predictive depth mass averaged over validation:
99.7906%, 0.1047%, 0.0698%, 0.0349%. With each incoming prior held
fixed under the fitted time filter, forced depths 0/1/2/3 score
2.758208 / 3.103393 / 3.103337 / 3.103337 BPB. Incremental gains:
−0.34518, +0.0000555, −0.000000219 (row jackknife SE 0.00348,
0.00000518, 0.000000026). These interventions do not re-filter history.

Swapping distant prefixes at lag 32 gives ΔBPB −4.55e−8
(paired block SE 2.76e−7). Random unseen two-hop prompts with reversed
destinations, identical token counts and shared suffix: zero of 512
pairs correct in both directions at every depth and for the mixture.
This is a zero-shot format stress test; no relation-specific training.
With four routes, every positive-depth read lands in a hull of only
four prefix distributions. Positive pseudocounts keep paths open but
do not ensure useful depth. The checks compare dense powers, conditional
likelihood, the four read-factor log scores by finite differences, causal
masking, shifted labels, checkpoint replay and disjoint GPT storage.

### Frozen CORE comparison

All 22 tasks, 91,037 examples per model. Pool shard counts within each
task before baseline centering. R45 memory scored 0.004800 and R54
0.006420. Both had 0/48,706 exact continuations. PIQA improved from
866 to 899 of 1,838, while CommonsenseQA fell from 255 to 239 of 1,221.
Language identification fell from 2,526 to 2,502 of 10,000. This single
run does not establish a reasoning advantage. Each model required five
shared boundary repairs for empty multiple-choice continuations, so the
comparison is unofficial. All shards passed gold isolation and long-scan
parity checks. R54 checkpoint SHA256:
`996cfda33b464a7e018b8dfcdebfb02531ae03a9aabb2818b6a520bb9d467dfe`.

## Derivation before implementation

Can EM maximize the output in closed form? Yes for free categorical rows.
For the same observed token the mixture of paths must be summed **before**
predicting; selecting a single best path would change the objective.

Let a state be (controller k, site i). After observing the row's fixed BOS,
draw the first predicting state from pi. Each state emits a target y via
B[i,y], then moves according to A[ki,lj] = T[k,i,j] S[j,k,l].
Thus the joint likelihood of the row is pi[z1] times the product of
emissions and the product of the n-1 transitions. Reset only between packed
rows; a BOS inside the row is an ordinary observed symbol. For the local
byte pilot a separate BOS starts each row. All tables are stochastic.

For prior p_t let c_t = p_t b_t, with b_t the column of repeated site
likelihoods. Filter a_t = p_t .* b_t / c_t and predict p_{t+1}=a_t A.
The reverse message is h_n=1, h_t=A(b_{t+1} .* h_{t+1})/c_{t+1}.
Then gamma_t=a_t .* h_t, xi_t=diag(a_t) A diag(b_{t+1} .* h_{t+1}/c_{t+1}).
Aggregate xi via one matrix multiply over flattened batch/time; sum out
l for T, i for S. For B, scatter gamma summed over controllers by observed
token. For pi use gamma_1. These counts belong to the parameters at the
time of inference; never re-factor old derivatives with new weights.

Each M-step row maximizes sum_i (N_i + delta) log theta_i subject to
sum theta = 1. Stationarity gives theta_i = (N_i+delta)/(sum N + d delta).
Positive delta gives a strictly concave row problem and the unique MAP
solution under Dirichlet(1+delta); delta=0 gives ML when total > 0,
otherwise the old row is admissible. This is a conditional M-step, not a
global maximum of the observed likelihood. Shared logit parameters and
coupled smoothing generally lose the formula. Exact full batch EM improves
the matching penalized objective; streaming averages of expected counts
do not have that guarantee.

For prediction argmax_v sum_i p_site(i) B[i,v] is exact, with upper bound
max_i B[i,v] for any fixed v. The clean prediction matrix has rank at most
the site count. Increasing controller count alone cannot fix this bottleneck.
This is a falsifiable baseline, not an expectation of parity. Training stores
O(batch * length * states + states² + sites * vocabulary) values, never a
batch of vocabulary logits. Work is O(batch * length * states²).

## R08–R14: [context-dependent emissions](SRN-emission.md)

The conditional emission replaces the fixed convex hull while retaining
full-state smoothing and gradient-free parameter updates.

## R15–17: conditional Mac pilot

Add `--bpe --steps 1024 --emission both` to the Mac command below. Choices:
`trace` uses the low bit of each observed ID including BOS, `pair` uses the
two base-32 digits, `both` uses all three gates. Omit `--emission` for the
unchanged categorical baseline. `--flat-gates` fixes all gates at one.
For CORE use `python -m scripts.srn_core RUN BUNDLE --both` for the frozen
96-site combined model only. Keep run directories separate.

WikiText-2, seed 42, same 2,097,152 sampled targets and 65,405 validation
bytes as R06. Seconds are training only. Numerical rank counts singular
values above 1e-5 times the largest; entropy rank is exp(entropy of the
normalized singular values). Both use the final predictions of 414 rows.
Delta is the change in final-target BPB after reversing earlier input IDs
with BOS and the last input fixed. This also disrupts nearby syntax.

| sites / gates | BPB | seconds | rank | entropy rank | delta |
|---|---:|---:|---:|---:|---:|
|96 original|2.7954|5.37|82|28.84|+.1941|
|140 original|2.8242|7.54|81|23.94|+.2002|
|96 flat GIS|2.7912|10.23|96|32.22|+.1541|
|96 trace|2.7685|9.02|296|48.83|+.1808|
|96 pair|2.7429|9.72|412|175.58|+.0914|
|96 both|2.7338|10.44|414|162.93|+.0926|
|1 both|3.0182|6.62|356|119.65|+.0056|

The 96-site combined model has 184,896 entries vs 183,400 for 140 sites.
GPT scored 2.3461. One site removes predictive dependence on the hidden
chain. Rank rose but the history intervention weakened. This result is
consistent with improved local prediction; it cannot establish reasoning.

Online GIS averages data counts and rescales current model counts to the
running row exposures, skipping unobserved gate rows. The first trace run
stopped on an invalid weight. All reported conditional runs limit row log
spread to 18 before exponentiation. Neither this bound nor the streaming
approximation inherits the exact ascent theorem. MLX processes one 2048
position training batch, never the full time × site × vocabulary tensor.
Peak sampled RSS across completed training runs was 709.6 MiB.

R17, frozen combined model selected by validation BPB: unofficial CORE
0.005654 vs R07 0.014322 on 91,037 examples (22 tasks). Both got 0/48,706
exact continuations. Same five empty-option boundary adjustments as R07.
The 100-example cap per task gave 0.001994 vs 0.010820 and changes the
few-shot pool. No model updates between evaluations. The integrity checks
cover tiny enumerated paths and N/M, constant-factor parity, causality,
one tiny ascent step, weight intervention and replay, plus CORE gold
isolation and selected MLX vs torch comparisons. No exhaustive numerical
equivalence claim for all prompts. This is a Mac-only experiment.

## Research pilot on Apple Silicon

From the repository root in a Python environment with torch 2.9.1, numpy,
filelock, jinja2 and mlx 0.33.0:

```bash
MODEL=srn-mac bash runs/speedrun.sh --data /path/to/wikitext-fixtures --output /new/output/path
```

The input contract is two gzip JSON arrays of WikiText-2 strings
(`train.json.gz`, `validation.json.gz`), pinned in `scripts/srn_mac.py`.
These are external fixtures; no corpus, checkpoints or environment files
are included in the fork. `--torch-srn` selects a CPU recurrence for comparison.
MLX uses batched dense products and indexed additions, then transfers only
the reduced counts to the host for the same M-step as PyTorch. The online
update interpolates expected counts with step size (step+1)^(-0.6).
Use a fresh output directory. Only final inference weights are saved.

One small M3 run (fixed seed, FP32): 256 updates of 32 x 64 byte targets,
uniform random offsets with replacement, the same batches for both models.
Validation is the first 65,536 bytes of the separate validation split, with
a fresh BOS per row. No test split, pretrained features, or external tools.

| model | weight entries | BPB 0 | BPB 128 | BPB 256 | training seconds |
|---|---:|---:|---:|---:|---:|
| SRN 2 x 96, MLX E-step | 43,680 | 8.016 | 3.454 | 3.304 | 1.512 |
| upstream GPT 2 x 32, CPU AdamW | 49,290 | 8.006 | 3.716 | 3.324 | 2.227 |

Timings exclude shared sampling, validation and initialization. The CPU/GPU
difference, single seed, byte vocabulary, short context, AdamW instead of
MuonAdamW and tiny horizon preclude extrapolation. The gap shrank with
training. These are not CORE scores. Tests cover brute-force path marginals,
causal prefixes, readout intervention, MLX/torch counts and weight replay.

## Research protocol R02–R07

Use the same validation split, fixed seeds and `--steps 1024` at 96,
128 and 192 sites. At 256 sites train 4096 steps and also report step
1024 to isolate the capacity change. The GPT control has unchanged size.
In R06 train a fresh 1024-entry nanochat RustBPE vocabulary on train only.
Compare validation BPB at a fixed number of sampled token positions. BPE
changes both bytes seen and effective context. Choose the lowest BPE SRN
validation BPB **before** opening any CORE questions in R07. Keep separate
weights and no feedback from either model to the other.

R06 requires rustbpe, tiktoken. Use `--bpe --sites N --steps 1024` on
the Mac pilot for N in 96, 128, 192, 256, each in its own directory.
Token lengths are measured before UTF-8 decoding. The training data fits
the tokenizer; the validation prefix ends at a complete 64-token row.
`bpe.json` is a list of token byte strings in rank order encoded in hex.

For R07 the Mac command is `python -m scripts.srn_core RUN eval_bundle.zip`
with PyYAML and the archive from `scripts/base_eval.py`. Use `--tasks`
with zero-based indices to split the run. The evaluator reads only the 22
configured datasets, renders upstream prompts with the upstream few-shot
seed and scores the continuation after causal filtering. The MLX filter
batches rows, uses 32-step scans, and projects all 1,024 symbols only at
scored positions. It checks agreement against PyTorch before opening
the benchmark. The recurrent state can run beyond its 64-token training
length; evaluation uses nanochat's 2,048-token left crop, treating the
first position as the initial BOS slot. This is an extrapolation experiment.
Score = unweighted mean of (accuracy - chance)/(1 - chance) over tasks.
`--cap` is for debugging only. No competition results are implied.

### Results on M3

All rows use a 2-controller SRN and an independent two-layer, 32-wide
GPT. Step 1024 uses 2,097,152 target positions. Times below are for the
training portions through step 1024 (MLX E-step vs CPU PyTorch).

|run|vocabulary|sites|SRN BPB|GPT BPB|SRN seconds|GPT seconds|
|---|---|---:|---:|---:|---:|---:|
|R02|byte|96|3.1577|2.8285|5.24|7.99|
|R03|byte|128|3.1186|2.8285|6.12|8.02|
|R04|byte|192|3.1442|2.8285|7.69|7.90|
|R05|byte|256|3.1763|2.8285|8.67|7.95|
|R06|BPE|96|2.7954|2.3461|5.39|12.18|
|R06|BPE|128|2.8107|2.3461|6.20|12.04|
|R06|BPE|192|2.8544|2.3461|8.17|12.11|
|R06|BPE|256|2.8692|2.3461|9.33|12.11|

The R01 ordering had reversed by step 512. R05 at 4096 steps gave
3.1148 vs 2.5861 BPB in 44.51 vs 31.77 s. R06 covers 5,317,310 sampled
training bytes and 65,405 validation bytes. R06 GPT outputs were identical
across SRN sizes (identical GPT checkpoint hashes), so these are paired
controls, not four seeds. R07 selection: 96 sites, 117,312 weight entries,
checkpoint SHA256 `26e0793fa5e3efa7b102a099bc923be3afe1bf6053a407668aac1126f56b3703`.
The tokenizer and split are shared, model weights never are.

### R07 held-out CORE research result

The selected frozen SRN reached **0.014322** over 22 tasks (91,037
examples, no task cap). The competitive target is >0.256525. This is a
Mac research measurement with a small vocabulary and **one scoring
deviation**, not an official leaderboard entry. On one ARC-Easy and four
PIQA examples the longest common prefix consumes an entire choice. The
upstream mean over zero tokens would be NaN. For those examples, move
the scoring boundary back one token for *all* choices, without using gold.
Changing all five outcomes can move the macro score by at most 0.000224.
Gold labels are read only for few-shot examples and final grading.

| task | correct | total |
|---|---:|---:|
|HellaSwag zero-shot|2534|10042|
|Jeopardy|0|2117|
|Wikidata|0|20321|
|ARC Easy|612|2376|
|ARC Challenge|290|1172|
|COPA|43|100|
|CommonsenseQA|492|1221|
|PIQA|950|1838|
|OpenBookQA|104|500|
|LAMBADA|0|5153|
|HellaSwag 10-shot|2534|10042|
|Winograd|137|273|
|Winogrande|613|1267|
|Dyck languages|0|1000|
|LSAT AR|57|230|
|CS algorithms|0|1320|
|Operators|0|210|
|Repeat copy logic|0|32|
|SQuAD|0|10570|
|CoQA|0|7983|
|BoolQ|2033|3270|
|Language identification|2502|10000|

All nine exact continuation tasks scored zero. HellaSwag gave the same
aggregate accuracy with and without demonstrations. This does not establish
identical per-example decisions. No paired GPT CORE run or 8-H100 timing.
The MLX path was compared to torch on synthetic cases for all three task
types and a long scan. Full-corpus bitwise equivalence was not tested.

### MPS precision control

On macOS with MPS, run `python -m scripts.srn_mps DATA RUN/bpe.json`
in separate processes with `NANOCHAT_DTYPE=float32` or `bfloat16` and
CPU fallback disabled. Same R06 GPT architecture, seed, batches and
1,024 AdamW steps. The tokenizer is the only artifact reused.

| compute | BPB | s | tokens/s after step 64 | tensor MiB | driver MiB | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 2.3461 | 11.17 | 233203 | 43.34 | 92.94 | 636.6 |
| BF16 | 2.3647 | 11.72 | 208981 | 34.21 | 116.88 | 662.5 |

Training time here includes sampling and transfer. Memory figures are
sampled maxima, not additive. Tensors and driver usage were sampled after
forward and optimizer steps, RSS externally over the entire worker. BF16
saved 21% of live tensor bytes here, without reducing driver memory or
RSS. This single small-model run does not establish the effect on d12.
The SRN EM recurrence remains in FP32.

## Experimental CUDA integration (not run)

`MODEL=srn bash runs/speedrun.sh --sites 64 --controllers 2 --steps 5000`
uses the upstream tokenizer and ClimbMix preparation, then torchrun on
8 CUDA devices, reduces expected counts before each update, saves the
base weights, and calls upstream validation BPB and full CORE. Defaults
target 524,288 tokens/update, not a known compute-optimal horizon. This
path requires the original speedrun infrastructure and separate validation
before a competitive run. Sequence recurrence is still serial in time.
Unset MODEL retains the original GPT pipeline, including SFT.

## R18–26: dynamic transitions on Apple Silicon

[Derivation and limits](SRN-transition.md). Add `--dynamic` to the Mac
`--bpe --emission both --steps 1024` run; `--no-shrink` disables the
per-step 0.997 power on emission gates. Evaluate the frozen run with
`python -m scripts.srn_core RUN BUNDLE --dynamic`. The R26 pilot uses
32 context coordinates, 96 sites and two controllers (223,813 scalars).
It keeps the same training positions, train-only BPE and validation slice.

| Model | validation BPB ↓ | unofficial CORE ↑ |
|---|---:|---:|
| R06 categorical | 2.795374 | 0.014322 |
| R15 conditional | 2.733848 | 0.005654 |
| R26 dynamic | 2.837036 | 0.008436 |
| R26 without shrinkage | 2.833635 | unmeasured |
| paired GPT | 2.346138 | unmeasured |

R26 trained for 12.46 s of update time (MLX peak 45.54 MiB, paired
process sampled RSS 679.4 MiB). Checkpoint SHA256
`bc0fc7ca4fef77770ae6b77d0264814ef81198852b2c1ed135c1f27b8e3a3e3a`.
The route masses were .83334 recurrent and .07576/.03964/.02926/.02200
at lags 0/1/8/32. Remote reversal changed final BPB by -0.000080;
disabling both distant reads changed it by -0.004553. Without shrinkage
the deltas were -0.000023 and -0.005307. The rank was 414/414 but the
remote context gave no demonstrated advantage. Single seed only.

All 22 CORE tasks, 91,037 items, five shared boundary repairs as in R17.
Combine shard counts before centering. Exact continuations: 0/48,706.
Language identification alone contributed 0.177558/22 to the score.
Six independent preflights checked label isolation and MLX/PyTorch
parity. Training checks include exhaustive transition statistics on
64 tiny paths, causal prediction, checkpoint replay and a separate
255-step affine power check. No speedup from powers is claimed on text.

## R27–35: retaining the source pair

[Specification and companion derivations](SRN-retention.md). Add
`--bpe --emission both --retain --steps 1024` to the Mac pilot; select
`--retain` in `scripts.srn_core`. This arm uses 229,956 scalar weights,
including a learned carry probability for each of 32 coordinates and 192
controller/site pairs. The MLX E-step credits both branches on a self-edge.
No GPT parameters, labels from evaluation, or gradient training enter SRN.

Training on the same 2,097,152 WikiText-2 targets took 13.13 s in SRN
updates (50.8 MiB MLX peak; paired process sampled RSS 725 MiB). The
65,405 validation bytes scored **2.771818 BPB** vs 2.837036 R26,
2.733848 R15 and 2.346138 paired GPT. Forcing every transition through
the recurrent operator after training scored 2.835268. This intervention
measures reliance on carry; the independently trained R15 is the relevant
baseline for whether adding carry helps. The frozen checkpoint SHA256 is
`f7be5f7874a256e530a6b591b03d5a1cd8be855462e7a46a56bcd66fb3f0e622`.

Running expected counts gave 22.38% carry and 71.44 effective sites
(exponential entropy of site occupancy). The four lag probabilities were
0.2590, 0.2529, 0.2446, 0.2435. Nearly uniform routing is compatible
with ignoring the token content. Output entropy rank was 182.57/414.
Reversing everything except BOS and the newest input raised final-token
BPB by 0.099825. Matched prefix swaps on 414 final targets tell a
different story. Positive deltas favor the real history:

| Newest inputs held fixed | BPB delta | paired block jackknife SE |
|---:|---:|---:|
| 7 | 0.000539 | 0.000474 |
| 15 | 0.000229 | 0.000202 |
| 31 | 0.000232 | 0.000197 |

Each of 23 blocks contains nine reciprocal pairs. These descriptive
errors do not account for training seed variation or all document
dependencies. The pilot does not establish a long-range gain. The
identity branch keeps the two existing state factors; the pilot does
not train a general permutation family or a deeper stack.

Full unofficial CORE: **0.001685** over 22 tasks / 91,037 items, five
shared boundary repairs, 0/48,706 exact continuations. Pool counts for
each task before centering. All six guarded shards passed gold isolation,
Torch/MLX parity and reference checks for permutation collapse, ordered
evidence products and 255 identical steps. The latter tests measure
algebraic equivalence on tiny matrices, not acceleration on real prompts.

## R36–45: restore the immutable anchor within each token

[Implementation specification](SRN-loop.md), [EM prefix correction](SRN-restart-em.md),
[more general attention proposal](SRN-persistent.md). Mac flags:
`--bpe --emission both --steps 1024 --loop anchor` or `--loop memory`.
Use `--loop` in the CORE runner only for the memory checkpoint.
Both pilots start from scratch on the same training positions as R15.
The current wrapper uses four fixed positive key features, trainable
site queries and trainable values. The prefix includes BOS and observed
tokens only. The read is an alternative emission route, not a repeated
query at every inner step. No time transition is replaced by the read.

| Arm | scalars | update s | MLX peak MiB | BPB | no restart | zero loop |
|---|---:|---:|---:|---:|---:|---:|
| anchor | 194114 | 13.45 | 42.58 | 2.981065 | 2.982379 | 2.978442 |
| memory | 292898 | 13.41 | 58.75 | 2.981661 | 2.982659 | 2.979721 |

Both are worse than R15 (2.733848). The memory route took 6.03% of
running posterior mass. Removing that route at inference scored 2.981669.
Swapping distant prefixes with the last 31 inputs fixed changed final BPB
by +0.00000674 (paired SE 0.00001374). These are single-seed results.

The memory arm learned restart probability 0.503502. For 496 pairs of
last-position priors from the first 32 validation rows, mean TV was
0.032526 initially, 4.45e-10 after eight steps without restart, and
0.016439 after eight steps with restart. The latter was unchanged to
six decimals at depth 1024. Training used eight steps; deeper checks
only examine the frozen auxiliary operator. FP64 serial vs powered
error was below 1e-15. No corresponding benefit to long-range
prediction was established. The frozen memory SHA256 is
`6392580223040d4deccfb427becb8f07a6dce2a18979e64f34afe15718c0e0a2`.
