# R76: separate site probabilities and the continuous residual stream

R75 computes sixteen 32-dimensional activations per position, then averages
their normalized linear projections. Moving the projection after the mean
is exact, but pooling before the nonlinear update changes the model.
Test that change explicitly. Keep the full five-controller × sixteen-site
filter. Replace the expensive vector update with one 32-vector per token
and a site read `mean_i(P[i,:]) @ site`. This is the expected destination
embedding under a uniform starting site, independent of the filter posterior.
The normalized token likelihood still depends on the entire latent path.

Use the R75 split, shift, seed, step-zero distribution, 0–16 transport
draws and at most two vector updates. Compare the tied compact stream,
one shared nonlinear block, separate two-round blocks and an explicit
one-token lag projection. The latter takes x[t-1], never y[t]. In the
second round read keys and values from updated past states. A wider local
window uses separate learned lag biases, keeping the positive-kernel read
for the older prefix. Screen at equal targets; do not infer long-context
reasoning from training loss or rank alone.

## Screen and integration

Two guarded screens (`r76screen`, `r76audit`) used the first 1,024 updates
of ClimbMix 00000 and scored the same 262,007 validation bytes from 06542.
Each run starts fresh. Rates exclude the first 64 steps. C is the compact
stream, M dual memory, F a 48-wide SwiGLU, U separate parameters for the
second refresh, L a lag projection, R the added RMS-normalized residual
and W a 48-position local window instead of 16.

| Arm | BPB | Targets/s |
|---|---:|---:|
| R75 | 2.639687 | 145916 |
| CM | 2.723914 | 219177 |
| CMF | 2.697284 | 206207 |
| CMFU | 2.678407 | 203848 |
| CMFUL | 2.679620 | 205180 |
| CMFULW | 2.659318 | 205358 |
| CMR | 2.639330 | 219443 |
| CMRW | 2.641326 | 219497 |
| CMFR | 2.648058 | 206849 |
| CMFUR | 2.641376 | 203287 |
| CMFURW | 2.633346 | 199429 |
| CMFULRW | 2.619719 | 204835 |

`r76full` selects CMFULRW. Load `cmfulrw-final.npz` with MLX and call
`next_token(params, prefix, arm=COMPACT)` in `nanochat.srn_repr`, using
the run's `bpe.json`. `SELECTED` remains the R75 compatibility default.
Up to 127 prefix IDs are supported; lengths beyond 63 extrapolate. The
probability filter retains all states; the continuous site representations
have been replaced by an intentionally different token-level model.

## Full results

48,397 updates, 99,117,056 targets, 121,216 optimized scalars. Step zero
3.98345778 BPB, final **2.26602569** versus R75 2.40243080 and local d2 GPT
2.207066. Training time 480.92 s including compilation, excluding validation,
data preparation and integrity checks. Warm 206,145 targets/s; sampled
RSS 573.3 MiB. Best and final both replayed with SHA-256
`5cd3cedba017f1721ce0087d52fd3eacc2b5fd841b54ac99120ba46672202e62`.
Compared with R75 the time gain includes cheaper input packing and a
different architecture. The same fused Metal filter is used.

On 810 joined 128-token sequences, rotate the first 64 tokens by one
example within each group of ten and measure mean loss increase at
positions 97–128, leaving positions 65–96 intact. R75 +0.00602 (batch
SE 0.00146), R76 +0.00708 (0.00144) bits/target. A positive response
does not prove reasoning or a significant difference between the models.

See [rank protocol](SRN-r76-rank.md). On identical 32×64 inputs, raw
R76 rank is 1.724. At the vocabulary projection input the results are:

| Model | Rank | Within-token rank | Within-token variance fraction |
|---|---:|---:|---:|
| Local GPT d2 | 23.181 | 23.890 | 16.50% |
| R75 projected site mean | 14.464 | 8.903 | 7.06% |
| R76 projected | 14.411 | 15.200 | 21.66% |

The within-token statistic subtracts the sample mean per shifted input
ID. It can reflect position as well as context. It is not an information
capacity estimate. The SRN projection is only one part of the output.
Single seed, reused validation split. Checks covered hashes, split,
suffix interventions, gradient and likelihood oracles, Metal VJP,
128-position extrapolation, and prefix/reload parity.
