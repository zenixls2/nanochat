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
