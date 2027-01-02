# Field capacity and independent reads at 785,104 FP32 parameters

R224 is the lossless R212full checkpoint. Starting with its initialization
(seed 107), remove 16 paired SwiGLU channels and their down rows from each
of four FFNs. This releases `4 × 16 × 3 × 96 = 18,432` coefficients, exactly
the cost of 16 more q, k, time and offset channels in three fields. New
columns use seed 226 and each original projection's empirical standard
deviation. The 16 learned clock biases repeat twice per layer.

R226 and R227 start from identical tensors. R226 has one 32-phase read
across 96 values. R227 has four independent 8-phase reads across 24 values
each. Their theoretical recurrent matrix sizes are 6,144 and 1,536 real
entries per layer, versus 3,072 for R224. These counts exclude clocks
and normalization state. The training implementation uses triangular
contractions, so these are not measurements of GPU memory.

Use `scripts/cfn226.py` with the R225 fused loss and flat Adam; R224 was
trained with the earlier implementation. Fixed endpoint: 48,000 updates,
98,304,000 shifted ClimbMix training targets, BPE1024. Separate guarded
reload via `scripts/cfn225_audit.py`, shard 6542, 103,680 targets over
262,007 bytes. Compare every FP32 probability before and after CFNL2.
Intervals resample 45 adjacent blocks of a reused development set; they
do not cover initialization variability or repeated model selection.

R226: 622.63 s, 355.1 MiB sampled worker RSS, 2,635,838 archive bytes.
BPB 1.856441079 versus 1.855840297 R224, delta +0.000601
[-0.002440,+0.003828], 26/45 blocks improved. Doubling the matrix at
the expense of FFN width did not improve aggregate BPB.

R227: 638.44 s, 350.5 MiB sampled worker RSS, 2,636,110 archive bytes.
BPB 1.856027077. Relative to R226 the paired difference is −0.000414
[-0.004513,+0.003236], 23/45 improved. Relative to R224 it is +0.000187
[-0.004208,+0.004146], 18/45 improved. Local Gemma4Compare seed 107
scores 1.832233657; R227 loses 43/45 blocks. Separate train and reload
guards passed for both configurations, including bitwise agreement on
106,168,320 probabilities per archive. Four reads retain similar point
performance while using one quarter of R226's matrix entries; this does
not establish equivalence or a throughput improvement.

## R228: selective retention

Keep R227 tensors, initialization and budget. At each phase channel use
`r = exp(-k^4/2)`, state `S ← r S + k [cos θ,sin θ]ᵀ v`, and accumulated
write energy `E ← r² E + k²`. Read using `softmax(q)/sqrt(1+E)` and
the current address. The production kernel evaluates all prefixes via
rescaling; the check independently iterates the recurrence. Its first
version decayed the constant 1 as well, failing before training. The
corrected reference initializes E to zero and adds 1 at read time;
the production rule and numerical tolerance are unchanged.

R228 completed in 613.00 s, sampled training worker RSS 360.1 MiB.
Separate fresh guarded training and reload passed, including the recurrence,
causal cuts, scan gradients, read intervention and all 106,168,320 FP32
probabilities after lossless reload. `r228/exits.npz` SHA-256
`0b1ae1b73660401a0ade90d3cb18cd1647d1733c376638e42b80e7b6ac6171de`;
`r228/weights.cfnl2` 2,635,549 bytes, SHA-256
`600f741ad9ace3f90f3d7830d27e1a286236514493293fb94cc96cd25c71b9ad`.

Reload BPB **1.852007276**. Paired delta vs R227 −0.004020
[-0.007424,-0.000086], vs R224 −0.003833 [-0.006674,-0.000861],
32/45 blocks improved in each comparison. Versus Gemma +0.019774
[+0.015209,+0.024055], 3/45 improved. The R227 comparison isolates the
retention rule with matched initialization. Both first 16-position bands
improved more than the last two; this does not establish longer memory.
These are marginal intervals without multiple-comparison adjustment.
## R228 worker RSS

The MLX-only worker `scripts.cfn228_rss` imports no Torch, reads 16 batches
at a time and skips unused random depth tensors. A separate guarded reference
job checked all 48,000 shifted batches and raw/expanded initialization
bitwise. Training and reload each passed a fresh guard. Sampled worker peak
360.1 → 106.8 MiB; MLX peak unchanged at 361.68 MiB. The separate audit
used 438 MiB. Training time 613.00 → 644.86 s. Retraining was not bitwise
deterministic: BPB 1.850703207 vs 1.852007276, paired difference −.001304
[−.004838,.002509]. The new CFNL2 archive preserved every probability bit.
Against TII-style Falcon Mini 1.860712116 the paired difference was −.010009
[−.014140,−.006109], 36/45 blocks; against Gemma Mini +.018470.
Intervals condition on these runs. No inference memory claim.

