# R77: isolate the vector path and the latent filter

`scripts/srn_repr_train.py`, ClimbMix shard 00000, R59 train-only BPE,
2,048 labels per step, same seed, depth sequence, FP32 Adam and validation
as R76. The latency excludes validation and data preparation; warm rates
start after step 64. The first 1,024 updates are a screening budget.

| arm suffix after cmfulrw | scalars | initial BPB | 1,024 BPB | warm tokens/s |
|---|---:|---:|---:|---:|
| R76 (prior run) |121216|3.983458|2.619719|205569|
| X vector |65632|3.957146|2.643353|587090|
| XW vector, FFN 336 |120928|3.957146|2.597411|334469|
| N no vector memory |116000|3.983458|2.633630|229706|
| Y coupled |121216|3.983458|2.618297|195062|
| YZ coupled, 12/48 lags |121180|3.983458|2.616748|195199|

X removes the entire latent chain, site emission, inner read and site
vectors. The two vector blocks still use attention with a distant kernel
and tied embeddings plus the shared 16-row lexical gate. D=0/1/2+ runs
0/1/2 vector blocks as in R76. XW reinvests the freed parameters. The
vector-only initial distribution differs because the SRN is absent; the
parameter budget and data match, not the initial likelihood. N removes
both vector memory reads, retaining the SRN's own prefix read and the
lag, feed-forward and embedding paths. R74 remains the historical
SRN-only control with a different lexical gate.

Y uses the shifted-input filter described at the top of
[the posterior note](SRN-r77-posterior.md). YZ shortens only the first
local window. In the Metal reverse scan the cotangent from the filtered
rows is added to the incoming transition adjoint **before** centering
the derivative of normalization. No token posterior is pruned. Separate
checks compare all learned gradients with an unfused full-vocabulary
prediction oracle and intervene on suffixes. The frozen interventions in
`scripts/srn_r77_audit.py` measure changes in held-out cross entropy.
These are model-dependent sensitivities, not estimates of true mutual
information. Validation was reused for screening.

## Full shard

48,397 updates from scratch, 99,117,056 targets per run on Apple M3.
Every new final checkpoint also attained the lowest sampled BPB in its run.

| model | validation BPB | update seconds | warm tok/s | peak RSS MiB |
|---|---:|---:|---:|---:|
| local GPT d2 (R59, CPU) |2.207066|573.5|—|591.7 paired|
| R76 (MLX) |2.266026|480.92|206145|573|
| XW |**2.154175**|288.99|343067|561|
| N |2.281461|405.57|244435|567|
| YZ |2.263268|477.17|207777|574|

XW beat the local GPT by 0.052891 BPB on these 262,007 validation
bytes. Hardware backends, model shapes and optimizers differ. This single
seed and repeatedly evaluated slice establish no leaderboard result.
XW changes both latent modeling and FFN width. Its 128-token remote
swap penalty was 0.00311 bits/token (batch SE 0.00127), vs 0.00619
(0.00135) for YZ and 0.00624 (0.00126) for N. Greater sensitivity
does not establish reasoning.

### Frozen R76

`scripts/srn_r77_audit.py` changes one operation at a time. Δ is
intervened minus intact NLL on the same validation tokens.

| intervention | BPB | Δ bits/token | row SE |
|---|---:|---:|---:|
| intact |2.266026|0|0|
| propagate rA without incorporating observed likelihood |2.266143|0.000297|0.000036|
| replace outer transition A by I, retain Bayes update |2.267412|0.003503|0.000445|
| remove inner transport from emission only |2.338877|0.184100|0.002680|
| mute both vector reads |2.316513|0.127584|0.002952|

All prefix-dependent vector and inner paths remain active in the
first intervention. No training labels were used for recalibration.
Rows are contiguous chunks; descriptive SE assumes independent rows.

### Context length

YZ at 1,024 updates, 2,048 labels/update, changing batch count inversely
with sequence length. The BPB column uses the original 64-token validation.
The next two columns use identical 102,400 validation targets with two
reset schedules, in bits per **token**.

| train width | BPB | reset 64 | reset 512 | warm tok/s |
|---:|---:|---:|---:|---:|
|64|2.616750|6.60860|6.56662|200347|
|128|2.622084|6.62351|6.57748|184634|
|256|2.616385|6.60732|6.55426|156046|
|512|2.621939|6.62219|6.56274|115454|

Less frequent resets also reduce BOS overhead. The 256 result invites
replication. No full-shard long-context run was selected.
