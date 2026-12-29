# R102: recurrent prefix versus R96 LT

Analytical design budget. The reference is `scripts/srn_r96.py::model("lt",4)`
and the Transformer branch of `nanochat/srn_parallel.py::heads`. R102's
feature map, decay and scan implementation are assumptions below. Charge
the actual implementation separately if they change.

## Matched control

Keep width 32, one stem and four uses of a second block, pre-norm gains,
residuals, SwiGLU widths 331/328, and the final sigmoid mixture of two
tied-vocabulary emissions with the same token bias. Share weights across
the four uses; **each use needs its own causal state**. Reset all five
states at each independent 64-token block and include the current input
before reading. Preserve shifted targets, data order, optimizer, schedule,
FP32, 32 sequences/update and 48,000 updates (98,304,000 targets). Use
the same validation split and summed mixture NLL divided by `ln(2)*262007`.
Train each architecture independently; replacing softmax changes its function.

Count one MAC as two FLOPs. Charge dense products including masked entries,
excluding gathers, RoPE, nonlinearities, normalization, scalar reductions,
elementwise arithmetic, backward and optimizer. LT uses four 8-wide heads:

| Forward work per token | LT MACs |
|---|---:|
| QKV and read projections | 5 × 4 × 32² = 20,480 |
| Scores and value reads | 5 × 2 × 64 × 32 = 20,480 |
| SwiGLUs | 96 × (331 + 4 × 328) = 157,728 |
| Emissions and router | 2 × (32² + 32 × 1024) + 32 = 67,616 |
| **Total** | **266,304** |

LT has 51,232 embedding, bias and output parameters, 8,192 block
projections, 63,264 FFN weights, 64 gains and 23 learned lag biases:
122,775 scalars. A recurrent arm retaining the projections and dropping
only the lag table has 122,752 plus any new learned coefficients. Count
only active parameters. FP32 weights plus two Adam moments cost 12 bytes
per scalar (LT 1,473,300 bytes), excluding gradients and intermediates.

## Prefix work and storage

For a concrete rank-four kernel take nonnegative four-component features
`k,q` derived without learned maps from the projected keys and queries
(e.g. pool each head then softmax), and concatenate values into `v` of
width 32. For scalar retention `a`, maintain

```
S_t = a S_prev + k vᵀ       z_t = a z_prev + k
y_t = (qᵀ S_t) / (qᵀ z_t + ε)
```

One rank component now weights a full 32-vector. The numerator alone
stores **4 × 32**, even though the output has 32 values. For the serial
update charge 128 outer-product accumulations and 128 read MACs, plus
four denominator MACs per layer. Separately allow 132 retention multiplies,
four mass additions and 32 output scalings plus a reciprocal per layer.
This gives **245,824 + 5 × 260 = 247,124 MACs/token** (494,248 FLOPs,
7.20% below dense LT). With no mass normalization subtract 20 MACs/token
and 20 state scalars across depth. Extra learned feature projections,
gates or transition matrices require their own ledger. Directly projecting
32 to `4+4+32` instead of 96 saves another 8,960 MACs/token and 3,584
weights across the two distinct blocks.

| FP32 decode history per sequence | Scalars/layer | Bytes, five layers |
|---|---:|---:|
| LT full KV at T=64 | 2 × 64 × 32 | 81,920 |
| Four full-width moments plus masses | 132 | 2,640 |
| Four full-width moments without masses | 128 | 2,560 |
| Strict 32-scalar prefix | 32 | 640 |

If **32 stored values total per layer** is the constraint, use four
8-wide channels, for example `s_i ← a_i s_i + b_i v_i`, `y_i = c_i s_i`
with scalar gates per channel. This changes which values each feature can
access. Budget 32 write MACs plus 32 retention and 32 read multiplies
per layer (245,984 MACs/token plus pointwise work with unchanged maps).
Four additional normalizers would raise storage to 720 bytes. A dense
rank-four transition `U(Vᵀs)` on a 32-vector instead adds 256 MACs per
application and, for static untied stem/loop factors, 512 parameters.

These are serial decode state sizes. LT's training graph forms 4 × 64²
scores per sequence per pass; one such FP32 tensor is 2 MiB at batch 32.
Materializing every 132-scalar prefix costs 1.03125 MiB per pass at that
batch. Neither estimates peak memory. Count scan composition, temporary
buffers, saved activations and recomputation separately. A dense masked
kernel implementation still pays for square products. A triangular LT
averages 245,824 + 5 × 65 × 32 = 256,224 MACs/token at length 64.
Report measured throughput, peak bytes and decode latency separately.

For an additional compute-matched full-width moment arm, move 67 FFN
channels from stem to loop (264/395): +67 × 288 = 19,296 MACs/token,
giving 266,420, within 0.05% of dense LT at unchanged parameter count.
Keep the original widths as the primary architectural comparison.

## Stability conditions

Start from zero. If `0 ≤ a ≤ ρ ≤ 1`, `k,q` lie on the simplex and
`||v||₂ ≤ B`, then `||z_t||₁ ≤ G_t` and `||S_t||_F ≤ B G_t`, where
`G_t = (1−ρ^t)/(1−ρ)` for `ρ<1`, else `t`. This follows by expanding
the recurrence into products of retentions. With gain-scaled RMSNorm,
`B = √32 ||gain||∞ ||W_v||₂` suffices. For `ε>0` the read is a
subconvex combination of values, hence `||y_t||₂ ≤ B`. Without the
denominator the bound grows to `B G_t`. Small overlap can still amplify
roundoff or gradients by `1/ε`; accumulate in FP32 and monitor minimum
mass, maximum state norm and nonfinite values.

For the strict 32-scalar version, `0 ≤ b_i ≤ 1−a_i`, `0 ≤ a_i ≤ 1`
and `|c_i| ≤ 1` bound each channel by its largest input norm. For a
general transition require a uniform operator norm below one for geometric
forgetting; `||U||₂ ||V||₂ < 1` suffices for `UVᵀ` alone. Include any
identity or diagonal path in that bound. Rank alone gives no contraction.
These bounds hold for fixed input streams; they do not bound the entire
residual network's Jacobian or establish accuracy parity.
