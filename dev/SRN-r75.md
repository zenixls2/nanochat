# R75: using vector states in the likelihood

`nanochat/srn_repr.py` contains the MLX model. `scripts/srn_repr_train.py`
provides `r75check`, `r75screen` and `r75full` through the guarded harness.
The selected `em` name means embedding and memory. Training uses FP32 Adam
with backpropagation, the R74 depth draws and schedule. No EM or pretrained
checkpoint is used. Prior trainers and checkpoints remain independent.

## Model and alternatives

The original control keeps the 66-row gate. All vector arms use a smaller
16-row log gate indexed by the shifted token modulo 16. The signed
initial state is the sum of learned 32-dimensional token and site vectors.
Each of at most two refreshes adds the read of RMS-normalized states and,
when enabled, a context read. Optional QKV projections tilt the R74 kernel
by a scaled dot product; optional residual SwiGLU uses 64 hidden units.
The optional refresh gate interpolates the two kernels and the two hidden
states. It evaluates both branches, so it does not save a layer at runtime.
The 16-step validation read is P1 P2^15, with the original 80-state filter.

Memory uses a causal 16-input softmax window with learned lag biases and
a separate normalized positive-feature read over older inputs. Its query
is refreshed from the site mean. Training computes both via masked products
over the 64 inputs. The older read admits running sums of outer products;
this implementation resets every sequence and has no cross-window storage.

Write `z_i = RMSNorm(h_i) Wout`. In the shared arm the site distribution is

    softmax_v(B[i,v] + gate[x%16,v] + mean_i(z_i) E[v]^T).

The joint arm replaces the mean by the corresponding `z_i`. Each row is
normalized before transport and marginalization. The shared term is a
uniform site mean, not posterior pooling. The joint arm splits the batch
into eight groups of four and accumulates gradients before one Adam step.
All arms keep all states. Unknown future prefixes with distinct memory
cannot be merged just because their 80 weights match.

`next_token(mx.load(path), prefix)` returns 1,024 probabilities for the
selected arm given up to 63 ordinary ClimbMix BPE IDs; BOS is inserted.
Use the matching `bpe.json`. The standalone API is independent of labels.

## Screen

First 1,024 updates of ClimbMix shard 00000 (2,097,152 targets per run).
Validation shard 06542, 103,680 targets / 262,007 bytes. The same
train-only vocabulary, initial predictions, loss and depth schedule were
checked. Counts include all optimized logits, excluding the 64 historical
clock entries unused by BP. These arms respect the 123k ceiling but have
different parameter counts. Throughput excludes the first 64 updates,
validation, cache preparation and integrity checks.

| Arm | Parameters | BPB | Targets/s | Projected rank |
|---|---:|---:|---:|---:|
| R74 control | 122656 | 2.912279 | 256984 | — |
| Small gate only | 71456 | 3.129101 | 265738 | — |
| E embedding + tied readout | 105760 | 2.669157 | 157115 | 15.43 |
| EQ + learned site QKV | 108320 | 2.739049 | 112245 | 7.88 |
| EQF + SwiGLU | 114464 | 2.714191 | 59662 | 12.04 |
| EQFM + memory | 117040 | 2.668088 | 57388 | 10.05 |
| EQFMA + soft refresh | 117072 | 2.649734 | 55697 | 11.53 |
| EM | 108336 | 2.639686 | 145709 | 14.11 |
| EFM | 114480 | 2.637103 | 67915 | 15.82 |
| EQFMAJ + per-site readout | 117072 | 2.649827 | 29124 | 11.64 |

Rank is the entropy rank of the centered covariance of projected vectors
over sites and positions on the first 32 validation sequences. The raw
hidden rank for EM at this point was 24.084. Both include token and site
identity. Rank alone does not measure reasoning. Select EM for its
speed/quality tradeoff: EFM gained 0.00258 BPB at under half the speed.
This reused validation set is a development comparison, not a blind test.

The [Metal VJP](SRN-r75-filter.md) raised warm throughput of the control
from 194,123 to 253,418 targets/s in paired 320-step runs; both scored
3.288438 BPB. The first run was unfused. Guarded checks covered split and
token hashes, initial likelihoods, suffix interventions, the normalized
full-vocabulary oracle, gradients at depth 16, compiled Adam moments,
joint accumulation, and checkpoint replay. Single M3 and single seed;
no generalization claims beyond these measurements.

## Full selected run

`r75full` started fresh at 3.98345778 BPB, repeated 2.63968650 at
1,024 updates and ended at **2.40243080 BPB** after 48,397 updates
(99,117,056 targets). Training took 671.84 s including compilation,
excluding preparation and validation; 147,552 targets/s after 64 steps.
Peak sampled process RSS was 593.0 MiB. Both `em-best.npz` and
`em-final.npz` passed replay and had SHA-256
`0d49da1c02262b074669f42adc3c9a9a3bf315a274d5eedb5660eb45c5a8ee87`.

Compared with R74 (2.622904, 579.04 s), the validation gain was 0.22047
BPB at 16% extra training time. The local d2 GPT remained ahead at
2.207066. Hidden entropy rank fell from 24.084 to 6.977 as BPB improved;
22 dimensions covered 99% of variance at the end. Projected rank ended
at 7.526. The early high rank did not persist.
