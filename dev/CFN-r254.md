# R254 — full update-bound comparison

R233 seed 107, 785,104 FP32 parameters, ordered lookup gradients in
both arms. Same 48,000 updates on ClimbMix shard 0 (98,304,000 targets),
same order and schedule. Only B applies the R250 limits after Adam.
The bound adds no persistent parameter history. Each arm saved only its
endpoint; the independent audit reloaded SHA-pinned weights and reproduced
all 106,168,320 validation probabilities bitwise after CFNL2 recovery.

| arm | seconds | sampled RSS MiB | max absolute step | max relative L2 | CFNL2 bytes | BPB |
|---|---:|---:|---:|---:|---:|---:|
| A | 740.20 | 132.7 | .01951231 | .01776665 | 2635021 | 1.851643356 |
| B | 733.05 | 134.0 | .01000023 | .01000000 | 2635050 | 1.849741169 |

On shard 6542 (103,680 tokens, 262,007 bytes), B minus A was −.001902
with 95% paired block bootstrap interval [−.005344, +.001238], winning
24/45 blocks. The step limits passed the .010001 tolerance. The interval
failed the prespecified negative upper bound. B lost to R236a by .004167
and Gemma Mini by .017508. Retain R236a. One seed, reused development
validation, no full-run order perturbation or repeated timing trials.
The interval measures variation across blocks, not training runs.

Fresh guarded passes: `H22/r22/r254a.log`, `r254b.log`, `r254audit.log`.
Training: `scripts/cfn_stability.py`; audit: `scripts/cfn254_audit.py`.
