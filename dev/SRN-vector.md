# R72 — causal vector tables with an ordered probability transport

At a fixed prefix t, site i carries a signed four-vector h[t,i,:], initially zero.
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
load its state into a fresh `Vector()` (depth 16) and call `vector_trace`
with shifted prefix IDs and an entrance distribution per position.

Preflight checks compare zero-offset MLX counts to R70, enumerate three
ordered transitions at one position, test prefix causality and compare
the MLX sequence loss against PyTorch at depths 0, 1, 3, 8 and 16. The gap
check marginalizes all 1024 possibilities at one missing position.
These checks do not establish general reasoning or arbitrary-gap tractability.
