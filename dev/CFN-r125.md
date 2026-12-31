# CFN R124–126: conditional phase readout

Target: beat the language-only R104 endpoint (1.9014043816 BPB,
539,344 parameters) using 122,144 FP32 parameters. Keep BPE1024,
the ordered ClimbMix training stream, 48,000 updates of 32 × 64,
and the final checkpoint. No joint training, graph supervision,
teacher, weight transfer or validation-based stopping.

## Why these two arms

`scripts/cfn124.py` examined frozen R104 geometry. For nine square
96 × 96 maps the fixed Walsh representation retained 12.13–13.15%
of squared norm. The optimal eight Kronecker terms retained
28.19–30.34%, far below the threshold of recovering half the lost
energy. Five terms with free bases retained 18.66–20.21%.
The read gradient participation ratio over 32 training sequences
changed from 27.92 to 27.66 under projection. A small projected norm
alone does not establish that gradient directions collapsed.

For row vectors, let `D(a)` denote a diagonal matrix. Mixed finite
differences of `D(a) W D(b)` in coordinates i and j isolate
`W[i,j] e_i e_jᵀ` after division by the two step sizes. Thus if
the gate pair ranges over an open product set, the span dimension
equals the number of nonzero entries of W. `D(a) D(b) W` spans at
most the number of nonzero rows. Both maps preserve rank for positive
gates. This bound concerns a family of operators; learned activations
may be correlated and need not attain the bound.

Use R115 initialization and optimizer, seed 107. On each of the
three untied phase readouts let `a = 1 + tanh(u_prev)/4` and
`b = 1 + tanh(u)/4` for normalized layer inputs, with zero previous
input at the boundary. R125 uses the bilateral form; R126 puts both
gates before W. The local branch and posterior switch stay unchanged.

## Acceptance

`scripts/cfn125_audit.py` reloads all four endpoints by digest, checks
causality, compares two scoring paths on 103,680 tokens / 262,007 bytes
and checks the grouped models against FP64 on 512 positions. Report
R125 minus each comparator on 45 paired contiguous validation blocks
(10,000 bootstrap draws). For support of the placement hypothesis
require upper 95% limits below zero against both R115 and R126.
These intervals cover resampled text blocks on a reused development
split, excluding training-seed and architecture-selection uncertainty.

## Results

All three guarded jobs passed, including independent reload and scoring.

| Model | BPB | Training seconds | Sampled worker RSS MiB |
|---|---:|---:|---:|
| R104full | 1.901404381 | 519.45 | 527.4 |
| R115 | 2.095768672 | 583.99 | 406.1 |
| R125 | 2.097267709 | 655.47 | 411.2 |
| R126 | 2.098872892 | 641.48 | 412.0 |

R125 minus R104: +0.195863 [0.188032, 0.204013], 0/45 blocks won.
Against R115: +0.001499 [−0.002490, 0.005295], 18/45.
Against R126: −0.001605 [−0.006277, 0.002953], 22/45.
Both placement criteria failed. Max TV against FP64 for R125 and R126
was 2.436e−6 and 2.536e−6, respectively, with zero top-token changes
on the first 512 validation positions. All four scored 0/2048 on
unrestricted R87. Training seconds exclude validation and restarts.

## R127: signed tied embeddings

Return to R115. Split the 96 columns of AB into equal thirds; multiply
the last two blocks by row signs from token ID bits 0 and 1 respectively.
This preserves each row norm and can raise rank from 40 to 96: let all
three projection blocks select the first 32 coordinates and repeat each
of 32 independent coordinate rows four times in A. Within each quartet
the constant and two sign vectors are orthogonal. Each token still has
only 40 free coordinates. Retain the training protocol above, measure
rank and spectral participation and compare against R115 and R104.

Both guarded jobs passed. Training took 594.66 s (407.1 MiB sampled
worker RSS). Reloaded rank at relative tolerance 1e−5 rose from 40
to 96 and participation from 8.757 to 12.109 (R104: 96 and 10.673).
BPB rose to 2.101245400, +0.005477 [0.001116, 0.009916] vs R115
and +0.199841 [0.191888, 0.208262] vs R104. R127 won 16/45 and
0/45 blocks respectively. FP64 max TV was 4.822e−6 with zero
top-token changes on 512 positions. Unrestricted R87: 0/2048.
The higher embedding rank was achieved but did not improve BPB.

## R128 training loss partition and R129 allocation

`scripts/cfn128.py` samples one training batch every 750 updates.
On these 131,072 already-seen targets, frozen R115 minus R104 was
0.190405 BPB. Nearest matching token within 7 positions, farther
away in the window, or absent contributed 0.006883, 0.027468 and
0.156054 BPB respectively. The absent category accounts for 82.8%
of targets and 82.0% of excess bits. This offers little evidence for
a deficit specific to retrieving repeated tokens. The categories are
computed after prediction, and the diagnostic never reads validation.

R129 tests an alternative allocation in R115's local SwiGLU, shared by
both prediction branches. Reducing each group's width from 48 to 30
releases 8 × 3 × 12 × 18 = 5,184 weights, funding 18 independent
96-input, 96-output SwiGLU units. Concatenate the 240 structured and
18 independent units for training, and calculate them separately in
the FP64 oracle. Reuse seed-107 draws and rescale the down projection
for the changed fan-in. The remaining layers, stream and schedule
match R115. The experiment varies both sharing and hidden width.

R128, R129 and the separate R129 reload passed their guarded checks.
R129 took 582.48 s, sampled RSS 412.3 MiB. Reload: 2.103088397 BPB,
+0.007320 [0.002223, 0.012137] vs R115 and +0.201684 [0.193898,
0.209934] vs R104. It won 14/45 and 0/45 blocks respectively. FP64
max TV 2.591e−6, zero top-token changes on 512 positions. R87 unrestricted
0/2048. Retain R115 as the compact quality baseline.
