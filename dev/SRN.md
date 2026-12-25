# SRN: categorical emission before scaling

This experiment targets the **base** LM. No pretrained weights, sphere,
answer programs, neural readout, diffusion or SFT. The reference is
`dev/LEADERBOARD.md` at 92d63d4: full CORE > 0.256525 on 8 H100s,
training iterations timed separately, report validation BPB as well.
Run 6 averaged 0.262634 in 99 minutes. Local BPB cannot establish eligibility.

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

## Experimental CUDA integration (not run)

`MODEL=srn bash runs/speedrun.sh --sites 64 --controllers 2 --steps 5000`
uses the upstream tokenizer and ClimbMix preparation, then torchrun on
8 CUDA devices, reduces expected counts before each update, saves the
base weights, and calls upstream validation BPB and full CORE. Defaults
target 524,288 tokens/update, not a known compute-optimal horizon. This
path requires the original speedrun infrastructure and separate validation
before a competitive run. Sequence recurrence is still serial in time.
Unset MODEL retains the original GPT pipeline, including SFT.
