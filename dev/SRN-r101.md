# R101: frozen source factorization, inference only

The stem has no prefix dependence before its first read. Memoize
`softmax(norm(E) init_b)` and `norm(E) gain Wqkv` over the **1024**
vocabulary rows. This is a fixed-weight source table; never memoize a
context-dependent result by token. Rotation is applied after lookup.
Compute only KV on history replay. For N chunks of 16, length L=16N,
baseline-relative change in dense MAC per token is

    1024(N-1) - 3200 + 3200*1024 / total_tokens.

At N=4 this is negative for more than 25,600 tokens including setup.
This is a dense MAC guarantee only. Each historical replay adds RMS,
gain and rotation. At N=4 average replay is 1.5 per token, versus two
stem normalizations and one gain saved. No training or long-context
guarantee. N>4 is unsupported; a longer kernel would need a new budget.
The table includes the scaled 32-vector used by the latent transition,
consuming 540,672 bytes globally; 112 bytes/token savings
amortize that over 4,828 simultaneously cached tokens. Arithmetic
amortization uses cumulative tokens, storage amortization uses live ones.
Check changed GEMM shapes against original FP32 words before accepting.

## Measured on M3, MLX FP32

`scripts.srn_r101` uses the R100-D frozen decoder, no weight updates.
Original, separate replay and joined replay agreed bitwise on all
106,168,320 probabilities in eager inference and separately within
compiled inference. Reused ClimbMix 6542 BPB 2.136145707058446.
Source table setup 0.285 ms. Dense MAC change over 103,680 targets,
including setup once: −9,994,240. This is only a small fraction of total
work. Excludes e.g. lookup traffic, rotary operations and GPU padding.
Equal optimizations could also accelerate a new KV-only baseline.

Median synchronized 64-token forward ms, 40 rotating warm trials:

|batch / backend|R98|R100-D|R101|R101 joined|
|---|---:|---:|---:|---:|
|1 eager|3.672|4.463|4.118|3.837|
|1 compiled|2.362|2.405|2.385|2.428|
|32 eager|7.985|8.203|7.987|7.967|
|32 compiled|6.909|6.810|6.899|6.874|

Joined projects all contiguous historical rows together at offset zero.
No robust speedup. The batch-32 measurement has 2,048 live tokens,
below storage break-even. Keep this opt-in. Guard, checksum, isolation,
suffix and all-ID controls passed; sampled peak RSS 454 MiB.

Theory reviews: [field expansion](SRN-r101-fields.md),
[diagonal quantum channels](SRN-r101-quantum.md),
[fixed graph cost bounds](SRN-r101-bound.md).
