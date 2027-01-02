# CFN R240, R241, R239: isolate three changes to R233

Each arm starts from identical R233 raw weights (base seed 107), four
12-channel heads per Field, value width 24 per head, FFN width 352,
785,104 FP32 parameters. Training-only screening uses the first 4,096
batches and evaluates the next 128 without updates. No screen exports.

| Arm | Per-head change | Nats/target | Δ vs control | Batches won |
|---|---|---:|---:|---:|
| R233 | Current control | 4.134509 | — | — |
| R240 | One past-only residual correction | 4.092454 | −.042055 | 115 |
| R241 | Project off the preceding raw value | 4.139786 | +.005277 | 51 |
| R239 | Normalize query logits by RMS | 4.089820 | −.044690 | 115 |

For causal read matrix K and its strict lower triangle L, R240 returns
K(V−.25 LV). The uncorrected past memory supplies the correction, so
there is no iterative neural block. R241 subtracts the component of v_t
along v_(t−1), dividing by max(1e−8, squared previous norm). The first
value is unchanged. This tests only adjacent raw-value orthogonality.
R239 divides query logits by sqrt(mean(q²)+1e−5) before channel softmax.
Checks compare packed reads to explicit recurrence and to the effective
kernel applied to raw V, and verify causal cuts and shifted gradients.

The first launch stopped before the integrity suite on a macOS pressure
query timeout. A fresh guarded run passed. R233 previously scored 4.067049
in the R229 screen; the cause of the rerun discrepancy is unresolved.
The two leading candidates differ by only .002634 nats/target, so both
advance to 48,000 steps, R240 first. Compare each fixed endpoint to the
same frozen R236a (R233 seed 107) on shard 6542. Treat results as
exploratory; neither a single run nor block resampling quantifies training
variance.

## R240 fixed endpoint

48,000 steps took 736.15 s (133,539 targets/s), 111.4 MiB sampled worker
RSS, 396.68 MiB MLX peak. NPZ SHA-256
`e63b85aa7df4b8f6b292297f5aaeb8f354260df4eb9d7ae1ee6d1778391abc9b`.
Fresh guarded training and reload passed. CFNL2 (2,635,076 bytes)
preserved every weight and 106,168,320 validation probabilities bitwise.
R240 scored 1.846194859 BPB. Versus R233: +.000621, paired 95%
[−.003955,+.005933], 23/45 blocks improved. Versus Falcon Mini:
−.014517 [−.019275,−.009973]; versus Gemma Mini: +.013961
[+.010220,+.017678]. The short-run advantage did not persist; training
took 14.3% longer than R233. Keep the original read.

## R239 fixed endpoint

48,000 steps took 674.95 s (145,647 targets/s), 108.1 MiB sampled worker
RSS and 408.79 MiB MLX peak. NPZ SHA-256
`5337a5e0feca9377b6632e1664df2ac42f7ba40f931c8ff6654b05342bc72a29`.
Fresh guarded training and reload passed, including CFNL2 (2,635,308
bytes), bitwise weights and all 106,168,320 validation probabilities.
BPB 1.846865498 vs R233 +.001291 [−.002586,+.005206], 21/45 blocks
improved. Versus Falcon Mini −.013847 [−.019970,−.008396]; versus
Gemma Mini +.014632 [+.008897,+.019831]. R233 retains the lowest
observed BPB and training time among the three endpoints. Neither
change showed a clear improvement. R241 has no full-run score.
