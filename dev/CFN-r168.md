# R168: scale symmetry of the compressed FFN

Keep R161's seed, input transformation, tokenizer, data order, phase
memory, switch and 122,144 learned FP32 scalars. Only change the four
SwiGLUs. For normalized input x, gate a, value b and down vector d,
each hidden unit contributes

    d SiLU(aᵀx) (bᵀx + β),     β = 1/8.

At β=0, scaling b by s and d by 1/s preserves the function. In the
Walsh expansion the eight copies for each of 48 indices share this
symmetry. At β=1/8 the exact change for index j is

    (1/s_j − 1) R_j(x),  R_j(x) = β Σ_g d_gj SiLU(a_gjᵀx).

The guarded fixture applies all 48 scale changes simultaneously,
checks the finite response against this formula and the zero-bias
invariance, and finds 48 independent stacked R columns for each layer
at initialization. Also check identical non-FFN weights and the FP64
reference, causal suffix interventions and scan gradients. This test
does not establish independence from all other Jacobian columns or
conditioning on natural inputs. It targets 48/13824 = 0.347% of
coordinates per layer. The alternative projection of Adam steps off
the symmetry directions preserves the first-order function update.

Use only the reloaded 48,000-step endpoint. Require a negative upper
bound for paired 95% BPB difference vs R161 across 45 blocks. This
is a single-seed comparison on a reused development set.

## Follow-up: measure what the tying loses in function space

For a frozen compact checkpoint, compare gradients with respect to
expanded FFN coefficients at the same weights and on identical training
examples. Let P be the Walsh expansion for one projection, including
permutation and 1/sqrt(8) scaling. PᵀP=I. For a matrix G of per-example
loss gradients, the lost Gram matrix

    GGᵀ − (GP)(GP)ᵀ = G(I − PPᵀ)Gᵀ

is positive semidefinite. Its trace alone is misleading: averaging over
eight random signs also retains 1/8 of the energy in expectation. Split
the training sample in two, compare mean-gradient inner products across
splits and report each layer and gate/value/down separately. Distinguish
coherent omitted directions from large sample-specific noise before
reassigning parameters.

## Outcomes and R170 allocation

R168: 655.85 s, sampled worker RSS 434.8 MiB, SHA256
`88259d287249d77db9e5b8d17ae5fcc06ac8ecee71b9d56032fc2f86b9fd39fc`.
Reloaded BPB 2.076720537 vs 2.069007539 (R161), paired difference
+.007713 [.003378,.012189], 14/45 blocks improved. First 512 FP64
max TV 4.346e-6, no argmax changes, unrestricted R87 0/2048.
Reject the offset. Fresh guarded training and separate audit passed.

R169 (`scripts/cfn169.py`) passed independent guarded checks. Frozen
R161; 640 distinct batches at stride 75 from training shard 0,
20 groups of interleaved pairs of 16 batches each. Take the mean
gradient in each half, decompose by P and compute cross-half dot
products. Divide the mean cross product by the mean of the two
squared norms for alignment. All down projections had 20/20 positive
outside dot products. The samples can share documents.

| Down | Mean cross inside | Outside | Alignment inside | Outside |
|---|---:|---:|---:|---:|
| 0 | .00012304 | .00076813 | .05629 | .05056 |
| 1 | .00002475 | .00019398 | .03917 | .04363 |
| 2 | .00001699 | .00013471 | .04351 | .04922 |
| 3 | .00004292 | .00029993 | .10860 | .10815 |

Outside has seven times as many dimensions. Its alignment is similar
to inside. The highest raw outside dot product is down0, the highest
normalized alignment down3. Test these two directly in R170. Starting
from R161 initialization, give each half of the output channels its
own 4608-entry down map in layers 0 and 3 with identical initial values.
Reduce hidden units in layers 1 and 2 from 384 to 256 and rescale down
initialization by sqrt(384/256). Net cost 0; hidden width of residual
stream remains 96. No R168 offset. Same adoption criterion as R168.
This tests the net tradeoff, with no separate attribution to either
the middle-layer reduction or the increased end-layer capacity.

R170 guarded training and independent reload passed. SHA256
`08c4f6308df6e1c9bd30fc1e738727134bce1bec0ad8444965e3061af22486cb`.
592.79 s, 427.4 MiB sampled RSS. BPB 2.075783053, paired gap vs
R161 +.006776 [.002859,.010836], 15/45 improved. Gap vs R104
+.174379, 0/45 improved. First 512 FP64 max TV 3.043e-6, zero
argmax changes. R87 unrestricted 0/2048. Reject this allocation.
