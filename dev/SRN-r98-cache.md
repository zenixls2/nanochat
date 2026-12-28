# R98 proposal: read four joint states from one plain KV history

Research design only. Start from `srn_jointkv.block(..., arm="plain")`.
[R97](SRN-r97-results.md) reported 2.122235 validation BPB for plain entry
and 2.415057 for joint exit at 48k updates. The early ranking reversed;
write timing, feedback and FFN width changed together. Keep plain entry
as the reference and isolate the read.

## Write once, infer on demand

Keep the stem, four tied passes, 16-token chunks and two-softmax output.
Each pass uses its own current projected K,V and the same completed
history. Append only the last pass's **incoming** projected pair after
the chunk. Keep RoPE on cached K and learned V unchanged. No exit
reprojection, moment injection, raw residual, previous embedding or
per-layer history. Within a chunk, retain the current pass's causal
attention, including the diagonal on shifted inputs.

For historical position j, undo RoPE at its absolute offset on a scratch
copy and concatenate heads to get row K_j of width 32. This removes the
explicit positional rotation from the classifier. With one shared
32×4 matrix W across positions, heads and depth, compute

    p_j = softmax(K_j @ W)                    # across 00,01,10,11
    A_igj = R97 plain attention weight         # across history + current
    d_ig = sum_{j in history} A_igj p_j
    d_i  = mean_g d_ig
    m_i  = sum_z d_i[z]                       # mean history attention mass

Each head reads the same joint variable (two binary factors); four heads
do not define four different state spaces. For m_i > 0, d_i/m_i is the
mixture conditional on attending to history: sample a head uniformly,
then a source under its attention, then a state under that source's p.
Keep d unnormalized for injection so negligible history has negligible
effect. Never softmax over history again. With no history set d=0.
For a normalized row p, the moments are (p10+p11,p01+p11,p11);
the last component permits dependence beyond the two marginals.

## Minimal intervention

Keep `o = merge(A @ V_all) @ read` exactly as in plain. On the last pass
only, use the following residual before the existing FFN:

    e = moments(d - m * [1/4,1/4,1/4,1/4])
    a = h + o + e @ F                         # F: 3×32

Centering removes the uniform-state signal even as history mass varies.
Initialize W small and random, F zero. The initial forward function
matches plain at equal width; F can learn immediately, W receives its
first task gradient after F moves. Zeroing both stalls the branch.
At fixed weights this intervention leaves all attention and cache writes
unchanged, since the final pair precedes the addition. Training can still
change shared weights. This tests a history read; recurrent belief
transport or earlier injection would be separate experiments.

## What is recoverable?

`p` is a learned categorical posterior under the proposed conditional
model. Task loss alone gives no guarantee of calibration or identification
with an independently propagated belief. Recomputing p deterministically
does not invert the writer. Plain entry never encodes an independent
exit belief. Even R97 joint exit projects both K and V from one mixed
32-vector, generally insufficient to identify arbitrary h and three
independent belief coordinates. A K-only linear softmax also requires
linear log odds and cannot emit exact zeros with finite logits.

For comparison, R97 `encode/decode` stores V=h and adds three moments
to the first three pre-rotation key coordinates. Invert rotation, subtract
the known key projection of V, then map (x,y,c) to
(1−x−y+c,y−c,x−c,c). That recovers (h,b) algebraically up to roundoff
at the cost of changing the attention interface. It does not reverse
the full training computation. If testing agreement with a separate
belief, align write times and report held-out KL and moment error
against a fixed teacher; keep teacher traces outside inference.

## Cost and differentiation

Persistent FP32 history is B×H×(32+32) scalars for batch B and H past
tokens: 256 bytes/token/sequence, 12 KiB at H=48, 16 KiB after 64.
Persisting p would add 16 bytes/token and violate the interface.
Recompute once per chunk for the final read and discard scratch; a
materialized p costs 4BH floats, plus any inverse-rotation workspace.
The projection costs 128 multiply-adds per historical row per chunk,
plus softmax, rotation, four weighted sums per head/query and 96
multiply-adds per query for F. Repeated prefix reads accumulate with
context. Report temporary allocations, concatenation copies and training
activations separately from logical cache bytes.

For upstream row gradient u_j on p_j, let

    G_j = p_j * (u_j - dot(u_j,p_j))
    grad_W = K.T @ G
    grad_K_from_classifier = G @ W.T

Backpropagate through inverse rotation by its transpose and add the
ordinary key gradient. Attention also receives gradients via d and m,
including through the current keys in the softmax denominator. Preserve
the normal V path and accumulate all future chunk contributions through
the writer. No detach by default. A stop-gradient on classifier inputs
alone isolates that extra key path. One persistent pair does not bound
autodiff memory; checkpoint or recompute if necessary.

## Controlled measurements before adoption

* Compare width-328 plain with width-328 read (+224 parameters), then
  width-326 read (−192 FFN scalars, net +32). For exact parity use
  three learned logit columns and a fixed zero reference column:
  subtracting column 00 from every column preserves softmax. This costs
  96+96 scalars at width 326, restoring 122,775. Include width-326 plain
  to isolate narrowing. Match initialization and optimizer conventions;
  the reference parameterization changes optimization geometry.
* At matched cost replace p with the product of its marginals before
  pooling, and separately use a generic three-feature `tanh(K @ W3)`
  read with the same F. Compare frozen branch-off and classifier-input
  detach controls. Track history mass, entropy, p11−P(1*)P(*1),
  residual norms and cross-chunk gradients.
* Before scoring, extend integrity coverage for all new paths and run
  the required guarded checks. Verify branch-off parity, no-history
  parity, causal prefix invariance, single-pair lifetime, and loss and
  gradient agreement with explicit source/state summation.
* Pair seeds, shifted ClimbMix batches, schedule, precision and token
  budget. Report BPB overall and per chunk at 512, 1,024, 8,192 and
  48,000 updates, paired block intervals separately from seed variation,
  warm tokens/s, decode latency versus history length and peak memory.
  Treat reused validation as development data; reserve independent
  evaluation and keep MATH-500 excluded.
