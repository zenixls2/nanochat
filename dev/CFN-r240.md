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
