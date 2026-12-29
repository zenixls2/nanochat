# R101: can a field replace LastState replay?

**Recommendation.** For the frozen R100-D decoder, retain final K,V and
compute the historical decoder once at insertion if latency takes priority.
For bounded history memory, study a prefix of kernel moments plus a short
exact K,V buffer. The latter changes the numerical reader and has no
established BPB parity. Neither choice preserves the lossless 144-byte
record and all its guarantees at no additional cost.

## What propagates

In `nanochat/srn_compat.py::forward` (base audit), each of five reads
uses the same completed chunks. Only read index 4 commits sources, before
its residual update. For token j, project the normalized, gain-scaled
state once, rotate the key at its absolute position and leave the value
unrotated. Use the full merged rotated key to form
`c_j = softmax(norm(merge(K_j)) @ decoder)` once, or use stored belief
for the separate explicit arm. Current-chunk sources use the current
iteration's belief and projections. Keep them local until commit.

For one head (d = 8), write x = q / sqrt(d), k = rotated key,
u = (1,v), A = exp(tanh(compat)) elementwise, and b = query belief.
In real arithmetic with simplex beliefs, the per-row field is

    F = sum_{j <= i} exp(bias[min(i-j,23)]) exp(x·k_j) (bᵀ A c_j) u_j
    read = F[1:] / F[0].

Here bias[0] is zero after prepending. The identity follows from
`1 + bᵀ(A−11ᵀ)c = bᵀAc`; the factor lies in [exp(−1),exp(1)].
For non-unit rounded sums one can retain five channels `(1,c)` with
query `(1,bᵀ delta)` to represent the original additive expression.
Redistribution of arithmetic still changes FP32 rounding.

The electromagnetic analogy is superposition **before** division.
Static free-space Coulomb and outgoing Helmholtz Green functions scale
as 1/r and exp(iκr)/r in three dimensions. Neither gives this content
kernel or its lag mask. The relevant identity is

    exp(x·k) = exp(||x||²/2) exp(−||x−k||²/2) exp(||k||²/2).

The first factor cancels per row. A Gaussian fast transform in rotated
feature space is plausible; token distance alone gives no separation.
The clipped bias becomes constant, and old sources need not fade.
An FMM would need bounds on clustered source and query radii, interaction
counts, expansion order and direct near pairs. Even a tree with linear
node count can incur Θ(QN) direct pairs for Q queries and N sources
under a fixed geometric acceptance rule. Keeping leaf K,V for refinement
also retains linear storage. No Maxwell propagation speed or universal
linear-time guarantee follows.

## A streaming multipole construction

At chunk start t, summarize completed positions j ≤ t−23. Keep the
remaining at most 22 completed tokens exact, including their c. All
summarized sources have bias[23] throughout this chunk. After the fifth
read append the 16 final sources and move newly eligible entries into
the prefix for t+16. Never insert a source twice. During the reads,
evaluate the tail and causal local triangle directly with actual lags.

For multi-indices α with |α| ≤ p, keep per head

    M[α,a,:] += k_j^α c_j[a] u_j
    F_far = exp(bias[23]) sum_α (x^α / α!) sum_a (bᵀ A)[a] M[α,a,:].

This is a total-degree Taylor expansion of the exponential, with
R = binomial(d+p,p) monomials. Combine far and direct fields on one
scale before division. A row shift used for direct softmax must also
scale the far field. Even degree gives a positive scalar polynomial
in exact arithmetic; cancellation and overflow remain implementation
risks. A prefix cannot reproduce individual historical weights for
`trace`, arbitrary deletions, or a changed decoder without extra data.

No fixed finite separable basis is exact for unrestricted continuous
inputs: restrict to one coordinate, hold beliefs fixed and take distinct
keys s_j. The functions exp(s_j x) are independent by differentiating
at zero through order N−1 (Vandermonde matrix). This rules out a
fixed-rank additive exact field in general, without proving a lower
bound for every algorithm or a particular frozen finite corpus.

## Costs per sequence

Let T be a multiple of C = 16, L = 5, H = 4, B = 4 belief channels,
D = Hd, W = 22. Count arithmetic for history and attention only; omit
shared local projections, FFNs and vocabulary output. Stream reductions
without storing score matrices. For dense projections:

* R100-D replay projects C sum_{m=0}^{T/C−1} m = T(T−C)/(2C)
  historical rows, once per chunk, costing Θ(T(T−C)D²/C) for K,V.
  Decoder recomputation adds Θ(T(T−C)DB/C) in that arm.
* Caching final K,V takes 2DT words, plus BT if caching c. The final
  projection already exists. Computing decoder c once costs Θ(TDB).
  Both direct methods still score LT(T+1)/2 causal pairs per head,
  costing Θ(LHT²(d+B) + LTB²) with precomputed query mixing.
  The current fused Metal kernel limits row length to 64; larger T
  describes the mathematical reader and requires another implementation.
* Moments take H R B(d+1) persistent words plus at most W(2D+B)
  tail words and O(C(2D+B)) staging. With recurrent monomial generation,
  insertion costs O(THRB(d+1)); reads cost
  O(LTH[RB(d+1)+(W+C)(d+B)] + LTB²). Decoder insertion still applies.
  Linear dependence on T assumes fixed p. At p=4, R=495 and the
  prefix alone takes 71,280 words versus 2,304 for 64 packed records.
  This is a poor storage trade at the audited length.

## From truncation to BPB

If |x·k| ≤ S for every summarized pair, Taylor's remainder gives
relative error ε ≤ exp(2S) S^(p+1)/(p+1)!. This can be vacuous.
For ε < 1, fixed inputs and ||v|| ≤ V, denominator error is at most
ε relatively and read error at most 2Vε/(1−ε), by subtracting the
two normalized sums. This excludes floating-point error and changes
to subsequent queries, beliefs and committed sources.

For the actual two-expert output, let η_i bound both expert logit
perturbations in infinity norm and ρ_i bound the scalar route logit
perturbation, including all propagated effects. Log-softmax changes
by at most 2η_i, each log mixture weight by at most ρ_i, and log-sum-exp
is 1-Lipschitz in infinity norm. Thus for identical targets and byte
count M,

    |ΔBPB| ≤ sum_i (2η_i + ρ_i) / (M ln 2).

Obtaining those bounds requires controlling all five updates, normalization,
belief transitions and future history feedback, or measuring paired
outputs. A local field tolerance alone supplies no useful BPB threshold.
The R100-D replay comparison does not validate this approximation.
This is a theoretical proposal only; no tests or scoring were run.
