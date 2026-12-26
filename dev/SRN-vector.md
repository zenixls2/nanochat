# R72 — causal vector tables with an ordered probability transport

At a fixed prefix t, site i carries a signed vector h[t,i,:], initially zero.
The original `Vector(4)` control is defined below. `Vector(32)` is now the
default; see the width extension before loading a checkpoint.
Use the R70 weights, with s=accept[x_t]. For each round recompute

    q = rownorm(Q exp(h))
    k[t,r] = K[r,x_{t-1}] exp(mean_i h[t,i,r])
    v[t,i] = normalize_i(V[x_t,i] exp(mean_r h[t,i,r]))
    H[t,r,:] = sum_{u<=t} k[u,r] v[u,:] / sum_{u<=t} k[u,r]
    P = rownorm((.875 I + .125 q H) diag(s))
    h' = tanh(.5 h + .5 P h + 4 (s-.5)[:,None] (1+4q))
    p' = p P

All histories landing at a site share its next vector table and causal memory.
Thus summing their mass commutes with every remaining kernel and readout.
The outer controller/site joint stays intact for filtering; the inner read is
auxiliary. The ordered product preserves every inner path up to FP rounding.
Different token histories require replay, exponential in gaps. No claim of
recovering histories from final probabilities. At initialization s=.5, so
all offsets vanish and the fixed-depth baseline is unchanged.

For likelihood e set u[D]=e, u[l]=P[l]u[l+1]. If W is smoothed entrance
mass, f[0]=W/u[0], f[l+1]=f[l]P[l]. The accepted edge mass is
f[l,i] P[l,i,j] u[l+1,j]. Use R56 rejection credit for s and prefix
reverse scans for k and v. For tilted categorical q,v let b be a base row,
a=exp(offset-max offset), z=b·a. Each selected draw contributes additionally
b_j(1-a_j)/z expected rejected draws of j. Apply R70 damped updates to the
resulting proposal counts. Freeze the realized vector covariates during
this update; refreshing them changes the surrogate. This is conditional
online fitting, with no global EM ascent guarantee or BPTT. No new fitted
weights. Compare on the R70 stream, depth schedule and fixed-16 readout.

## Protocol

`scripts/srn_vector_train.py` checks the R59 initialization hash before use.
The 122,720 stored model scalars include the inactive clock; the inherited
all-zero history scratch buffer is excluded. Neither a past checkpoint nor
the held-out prefix enters the weight updates. ClimbMix shard 0 and the
training-only BPE must reproduce the R70 byte hashes. Validation uses
shard 6542, 103,680 target tokens, 262,007 bytes. Require the initial
fixed-depth score to match 3.9834580060090694 BPB within 2e-6.

The full run uses 48,397 batches of 32 × 64 targets and uniform forced depth
0–16 with generator seed 58. Evaluate after steps 256, 1024, each multiple
of 8192 and the final update. Retain best logged validation and terminal
checkpoints separately and replay both. Compare terminal with terminal;
the selected minimum is a validation statistic. To inspect a trained model,
load its state into a fresh `Vector(width)` (depth 16) and call `vector_trace`
with shifted prefix IDs and an entrance distribution per position.

Preflight checks compare zero-offset MLX counts to R70, enumerate three
ordered transitions at one position, test prefix causality and compare
the MLX sequence loss against PyTorch at depths 0, 1, 3, 8 and 16. The gap
check marginalizes all 1024 possibilities at one missing position.
These checks do not establish general reasoning or arbitrary-gap tractability.

## Width 32

The paired GPT uses `n_embd=32, n_layer=2`. Keep the SRN's 16 sites and
16-round evaluation. `r72wide` stores a 32-vector per site as eight groups
of four signed coordinates. Group b has gain g_b=.5+(b+.5)/8, b=0..7.
Multiply the input drive by g_b before tanh; propagate all 32 coordinates
through P and the residual. Q offsets average groups, K offsets average
gain-weighted groups and sites, V offsets average all coordinates at a site.
The one-group case has unit gain. The different nonlinear responses are
tied to the same four learned routes, with no extra free parameters. This
matches the numerical width, not the GPT projection family or compute.

The original `r72full` run predates config files and requires `Vector(4)`.
For `r72wide`, use `config.json` next to the weights. Tensor shapes alone
cannot distinguish widths. The new preflight checks vector shape, separation
of neighboring groups and a probability intervention at identical weights.

## Four-coordinate control (completed)

The guarded run matched step zero (3.983457932 BPB) and completed 48,397
updates. Best logged validation 2.965842 at 24,576; terminal 3.002554 vs
R70 2.997012. Both saved checkpoints reproduced their scores. Training
updates took 1,368.6 s vs 665.2 s and sampled peak RSS was 542.8 MiB.
Rolling inputs 1–16 across batches changed predictions at 48–63 by mean
TV .020961 and increased loss by .000992 bits/token (R70 .017499 and
.000822). This sensitivity measure does not establish reasoning gains.

## Width 32 results

The guarded run passed the width intervention, identical token feature
check, split hashes, initial score (3.983457932), and both checkpoint
replays. Same 99,117,056 targets; lower BPB is better.

| Width | Best logged (24,576) | Final (48,397) | Remote Δ bits/token | Remote TV | Update seconds | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.96584247 | 3.00255411 | .00099232 | .02096147 | 1368.6 | 542.8 |
| 32 | 2.96583296 | 3.00255973 | .00099059 | .02096538 | 2022.5 | 550.9 |

All eight logged BPB differences were below 0.00006 in magnitude. With
shared routes and mean projections the measured gain is negligible at
1.48× update time. This single matched run does not test independently
learned 32-dimensional projections. Both arms degraded by about .037 BPB
after the best logged point.
