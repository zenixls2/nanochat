# R81 — tied reasoning with LastKV

Reference: [Cai et al., Last Layer KV Cache is All You Need](https://zefancai.com/LastKV.github.io), [implementation notes](https://github.com/Zefan-Cai/LastKV/blob/main/llm/README.md).

Keep R80-E's separately parameterized input block. Apply the same second
attention and SwiGLU block R times, recomputing Q,K,V from its latest input.
At chunk c, round l attends to

    [ last(c'<c-1), (1-g_l) local(c-1,l) + g_l last(c-1), causal(c,l) ].

Here `last` is the K,V projected **on entry to the final round**, and
`g_l=sigmoid(b_l)`. Use one scalar for the input block and one shared across
nonfinal recurrent rounds. The final round needs no blend. Use the receiving
block's position bias and output projection. Apply the R80 short/long read
difference only at the last round. Reusing the full input block's history
in parallel would skip the feedback into shallow computation. Train with
gradients through all chunks. No detached cache, top-k or auxiliary labels.

Controls: one vs three repeated rounds with per-layer history; three rounds
with LastKV. Fixed depth throughout to isolate the two effects. R80's
random bypass schedule is a separate historical comparison. Measure final
validation bits per byte and training speed on the same first 1024 batches.
At fixed weights also disable sharing or shorten the loop. This tests
predictive utility, not reasoning on a logic benchmark.

## Guarded MLX screen (M3)

`nanochat/srn_lastkv.py` implements the two modes, `scripts/srn_r81.py`
trains them. With the research harness, run `nano_research.py r81screen`
through `memory_guard.py`. Each arm starts fresh at 3.957146 BPB. Same
ClimbMix 00000 BPE and train stream as R80, 32 × 64 × 1024 targets, seed
75, same FP32 Adam schedule. Validation: reused 06542 slice, 103680 tokens,
262007 bytes. Warm rate excludes 64 updates, scoring and data preparation.

| Output | R | History | Scalars | BPB | Warm tokens/s |
|---|---:|---|---:|---:|---:|
| once | 1 | per layer | 121804 | 2.561984 | 246004 |
| tied | 3 | per layer | 121804 | 2.570393 | 164656 |
| last | 3 | LastKV, chunk 16 | 121806 | 2.567944 | 141006 |

With `last.npz` frozen, R=1/2/3/4 yields 2.596108/2.573407/2.567944/2.570283.
Switching only the history to per-layer at R=3 gives 2.567779. The
small trained-arm gap does not establish a causal advantage for deep KV.
One seed, short context and training, no full-shard or reasoning claim.
The additional [controls](SRN-r81-controls.md) are proposals.

`predict(p,x,rounds=3,size=16)` takes shifted time-major IDs. `size=None`
selects per-layer history. `chunk` accepts a completed state and returns
hidden outputs and a new state; keep rounds and weights fixed per stream.
At 64 inputs the [logical KV count](SRN-r81-causal.md) drops from 256 to
112 after promotion. This does not describe physical MLX buffers or BPTT.
Sampled RSS peak across the worker was 527.3 MiB. The integrity suite and
pins passed; checks include R80-E single-round parity, prefix causality,
partial chunk replay, nonzero cross-chunk gradient, normalized probabilities,
full-softmax vs Metal loss and parameter gradients, zeroed weights and
checkpoint reload. No performance claim for incremental generation.

## Placement audit and full-shard retraining

Compare the official [reusekv training implementation](https://github.com/Zefan-Cai/LastKV/blob/main/llm/train/custom_models/recurrent_transformer_aggregate_kv_v254_reusekv/modeling_recurrent_transformer.py):
the attention returns its own projected K,V next to the attention output.
The chunk loop rotates caches only after the last layer. R81 follows this
placement, retaining its own lag-based attention and tied reasoning weights.

```
last round input -> RMS -> QKV -> causal attention -> residual/FFN -> heads
                           | K,V
                           +--> current layer slot
                                -> previous chunk after completion
                                -> deep-only history one boundary later
```

The guard now compares the first chunk's final slot against an independent
one-round-shorter forward plus KV projection, rejects a post-FFN projection,
and checks every cache promotion and preservation of the first deep chunk.
`r81full` initializes all parameters and Adam moments from scratch; only
`last` trains for 48397 updates. Cache contents are computed per example,
never optimizer variables or checkpoint inputs. Record best logged and final
weights separately. Report validation minima separately from the final score.

## Full run and log-domain audit

99,117,056 training targets, 751.32 training seconds, 131,927 warm tokens/s,
525.8 MiB sampled RSS. Last and best logged BPB 2.110040, SHA-256
`ad956530cd89b014d8c5350a4db104f1ae0fd2d335bf2ccec78616ae7408c750`.
Learned previous-chunk deep fractions: stem .07756, shared .002655.
Older chunks use deep KV regardless of these fractions.

`r81audit` replays the frozen checkpoint with logsumexp over vocabulary
and branches. The probability-first metric underflowed for R=1. Added
an extreme-logit check against the Metal loss plus ordinary probability
parity checks. R=1/2/3/4: 3.660856/2.262931/2.110040/2.158333 BPB.
At R=3 replacing LastKV by per-layer history gives 2.118200. The main
difference is in chunk four (5.24928 vs 5.33160 bits/token). This is a
frozen intervention; the per-layer arm did not get its own full training.
R80-E scored 2.127012 with a different depth schedule. No general reasoning
result follows from one seed on the reused 64-token validation windows.
