# R97: shared vectors, joint beliefs and strict LastKV

Design and derivation, not a trained result. Reference: [Cai et al.,
Last Layer KV Cache is All You Need](https://zefancai.com/LastKV.github.io/),
[paper](https://openreview.net/forum?id=7EzHdJarRE).

## Diagnose the baseline

`srn_paths.transport` propagates a two-state mass inside one position.
`srn_fusion.forward` uses it for readout after computing the trajectory.
`srn_wave.wave` trains with a sampled history slot, mixes recent history
in the stem and first loop, then uses the first-loop anchor even for old
chunks. `srn_parallel.heads` removes the deep handoff. Neither measures
strict all-layer access to final historical KV. `srn_exits.begin` also
carries one lagged embedding; eliminate that side channel or recover it
from the token stream when testing a strict KV-only interface.

## A closed loop with two joint binary variables

For each shifted input position use one shared h in R^32, plus row masses
b on z=(a,b') in {0,1}². These four states are latent and have no assigned
semantic labels. Heads index read operations, not latent dimensions.
Start with a learned four-logit softmax of the local input. For any
four-vector let phi be its expectations of (a,b',a*b'). This is invertible:
given (x,y,c), recover (1-x-y+c,y-c,x-c,c) in 00,01,10,11 order.
Use the four masses directly for propagation to avoid subtraction error.

At layer l, with shared weights across the four loops, define

    R = RMSNorm(h) + phi(b) U
    Q,K,V = R Wq, R Wk, R Wv
    A_g = softmax((RoPE(Q_g) RoPE(K_all,g)^T)/sqrt(8) + bias + mask)
    o = concat_g(A_g V_all,g) Wo
    L_ij = B_ij + sum_r ([R,o] D)_r C_rij
    T_ij = softmax_j(L_ij)
    b+ = b T
    u = h + o + (phi(b+) - phi(b)) Wb
    h+ = u + SwiGLU(RMSNorm(u))

Shapes: U,Wb 3×32, D 64×r, C r×4×4. Across positions, first form
**all** current K,V from incoming states, then masked reads, then updates.
This ordering is acyclic. Small r limits the logit generator, not the
number of retained paths. B can favor identity initially. Include an
independent-product transition as an ablation. A joint conditional law
can implement the simultaneous flip mixture preserving equality of the
bits while each bit becomes uniform (exact with zeros; softmax limit).

For any realized input, summing weights of all paths ending at j gives
sum_i b_i T_ij by induction. This is exact in real arithmetic for the
defined belief-coupled dynamics: all paths at a position share h, b and
cache. It is not equality to a tree with path-specific nonlinear updates.
Two different unknown token prefixes generally produce different caches.
An exact unknown-gap query must retain those contexts or replay from the
fork; last-layer storage does not collapse the vocabulary tree.

Use a normalized output law, e.g. let M be a 4×2 row-stochastic readout,
q=b_final M; return sum_g q_g softmax(z_g(h_final)). If retaining R95
depth fusion, map each updated belief through M before that fusion and
keep the same head code for both controls. With mixture negative log loss
the component responsibility is q_g P_g(y)/P(y). For an upstream row
adjoint v=dL/db+, the direct logit derivative is

    dL/dL_ij = b_i T_ij (v_j - sum_k T_ik v_k).

Backpropagate the shared-state paths as well, including later cache consumers.
Do not detach b, read memory or transport. Targets only enter the loss.

## Exactly one historical KV per token

At chunk c layer l, concatenate `(K*,V*)` for every earlier token with
`(K_l,V_l)` for this chunk. Mask future local positions. Use absolute
positions across chunks, applying RoPE once. Every layer including the
stem reads the same old tensors using its own query. Append after all
rounds; discard intermediate history. No random depth commits, older
first-layer anchor, copied per-head history or previous-chunk blending
in this strict arm. No extra historical b tensor. Current-chunk working
storage and training activations must be counted separately.

Compare two distinct definitions, retrained separately:

* **Entry**: persist K_L,V_L as used by the last attention layer, from
  (h_{L-1},b_{L-1}). This is the standard last-layer projection. It cannot
  depend on an innovation computed *after* that projection.
* **Exit**: reuse the projections once more on (h_L,b_L), without another
  attention or FFN. This carries the final belief update. It costs 2048
  projection MACs/token at width 32, and moves the release point one
  refinement later. This is an extension, not a claim about the paper.

History-only sufficiency follows by induction over chunks if all future
functions consume only the cache, positions and new tokens. To make the
pair jointly recoverable in the exit arm, a stronger optional construction
is V*=h_L (or an invertible linear map thereof), K*=RMSNorm(h_L) Wk +
phi(b_L) U_k with U_k of row rank three. Undo RoPE, subtract the known
hidden contribution and right-invert U_k. This recovers the full joint
belief in real arithmetic, not its path history. Stability requires a
lower bound on sigma_min(U_k); orthonormal rows suffice. The proof needs
raw unnormalized h in V and no lossy storage. Generic projections of
R alone have no such guarantee. Recoverability does not imply the query
learns to use that information. Test small singular values and finite
precision reconstruction errors before making numerical claims.

For a history of T tokens with equal KV width and L attention applications,
strict storage ratio to all-layer KV is 1/L; the authors' one-chunk
blending variant is (T+(L-1)C)/(LT) for T>=C. With stem plus four loops,
L=5, C=16, T=64 the two ratios are .20 and .40. These compare equal
widths: four 8-dimensional heads give 64 K+V coordinates, not R95's 40.
The authors report competitive empirical performance, not a theorem that
arbitrary pretrained layer-specific histories compress without loss.

## Attribution order

First hold the four-head backbone, readout, optimizer, positions and data
fixed. Compare full layer history, authors' recent blending, strict entry,
strict exit and recoverable exit. Cross the selected cache with no belief,
readout-only, product marginals and joint feedback. Report active parameters,
projection and full training costs, allocated cache bytes and BPB by chunk.
Use a larger context and counterfactual binding groups, not BPB alone.
For the binary control preserve both marginals while changing c, testing
both a trained interaction and its removal. Predeclare separate seeds and
an untouched evaluation split before claiming a general advantage.
