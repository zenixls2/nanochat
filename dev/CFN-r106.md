# R106 — preserve the 96-wide R104 joint model

R96 LT has residual width 32, QKV 32×96 split into three sets of four
8-wide heads, and SwiGLU hidden sizes 331/328. R104 has residual width 96,
three distinct 96×160 field projections (4×16 + 96) and four 256-wide
SwiGLUs. Both predict 1024 tokens at context 64. The R96 LT checkpoint
occupies 494,218 bytes in FP32 NPZ. The comparison below changes CFN storage
precision only. It does not reduce parameter count or FP32 runtime memory.

Freeze R104 joint `79ee3a813746af223c76c075c60c40e4ec8d57b7660486c812c1f812ee87e3db`.
Pack sorted tensors into bit planes and keep the smaller of raw and LZMA.
Small tensors (<1024 entries) retain FP32. Integer modes use symmetric
rounding with FP16 max-absolute scales per 128 weights. No calibration,
training or evaluation inputs enter packing. All sizes include metadata.

| Storage | bytes | BPB | paired Δ 95% | R87 items / groups | changed argmax | transfer items | identical continuations / 11 |
|---|---:|---:|---|---:|---:|---:|---:|
| NPZ | 2162654 | 1.898048317 | reference | 428 / 1 | 0 | 273 | 11 |
| exact | 1847630 | 1.898048317 | [0,0] | 428 / 1 | 0 | 273 | 11 |
| FP16 | 964190 | 1.898051426 | [−.00000233,.00000886] | 428 / 1 | 7 | 273 | 11 |
| 8 | 545794 | 1.900683602 | [.00217,.00309] | 436 / 1 | 196 | 279 | 1 |
| 7 | 478982 | 1.906346369 | [.00741,.00918] | 426 / 2 | 407 | 230 | 0 |
| 6 | 410618 | 1.929918978 | [.03026,.03355] | 426 / 0 | 652 | 280 | 0 |

Only the exact archive reproduces all 539,344 FP32 words. Restore with
`cfn_pack.restore(path, {k:v.shape for k,v in cfn_wide.initial().items()})`
and convert each array to MLX. The model still fails the France example.
R87 group 142 survives down to 7 bits, where group 0 also passes.
No transfer group passes. Development benchmarks are reused.

Pair archive: store unsigned FP32 words and XOR deltas in bit planes for
language + joint, 3,504,324 bytes vs 3,695,128 separately packed and
4,325,308 original. `scripts.cfn106_pair.unpack` restores both byte-for-byte.
An initial float-container implementation failed on non-finite XOR patterns;
the corrected unsigned implementation passed a fresh guarded round trip.

Each run used an independent guarded integrity suite plus source and
checkpoint pins. Single-model checks include gradient parity, causal scan,
fresh-weight intervention, unique unrestricted scoring, cropped prompts,
24-step greedy replay and stage-matched paired validation (262,007 bytes).
The pair test checks bytes only. No MATH-500 or external inference logic.
