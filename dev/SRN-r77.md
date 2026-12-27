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
