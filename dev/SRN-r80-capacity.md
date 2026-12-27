# R80-D — what two branches can carry

Fix the observed prefix `c` and weights. Let `Z` select A with probability
`q`, and let `A,B` be the conditional next-token laws (marginalizing any
hidden state within each branch). Write `P = qA + (1-q)B`. All logs are
base two. In `srn_hybrid.py` both projections use the same deterministic
prefix vector; even the `hybrid` depth loop updates that shared vector.

## Information and capacity

By substituting `p(z,y|c) = p(z|c)p(y|z,c)` into mutual information,

```
I(Z;Y|c) = q KL(A||P) + (1-q) KL(B||P)
         = h₂(q) - E_{y~P} h₂(q A(y)/P(y)) ≤ h₂(q) ≤ 1.
```

Average over prefixes for conditional MI. With fixed emissions the channel
capacity is `max_q I(Z;Y|c)`: differentiating gives `KL(A||P)-KL(B||P)`,
with second derivative `-Σ_y (A(y)-B(y))²/P(y) / ln 2`. Thus distinct
heads attain capacity where the divergences agree. Identical heads give
zero; one bit requires disjoint supports and equal routing. A learned
router need not maximize this quantity. [R79](SRN-r79.md)'s .398026
bits/token measures model MI; its .081709 BPB gain compares log losses
on real targets. Neither estimates the maximum over routers.

For internal state `S`, the chain rule adds `I(S;Y|Z,c)` to the selector
MI. With `K_A,K_B` possible states the total is bounded by
`min(log |V|, h₂(q)+q log K_A+(1-q) log K_B) ≤ log(K_A+K_B)`.
Prefix-determined states add zero conditional bits. Continuous hidden
states retain the vocabulary bound. The one-bit limit concerns a sampled
selector; it does not bound information about the prefix in the real-valued
gate or the moving endpoints of the mixture segment.

## Propagation along a common observed prefix

Let `r` be the previous posterior mass on A (initially ½), and `a,b`
the two transition rows' probabilities of entering A. `prior` and
`predict` implement the same prediction and subsequent observation:

```
q = b + (a-b)r
P(y) = B(y) + q(A(y)-B(y))
r' = q A(y)/P(y)
```

Holding the cache and transition fixed, two incoming beliefs differ in
predictive TV by exactly `|Δr| |a-b| TV(A,B)`. Mix broadcasts one row,
so `a=b`: no previous selector belief survives. Recur and hybrid can
retain it. Transition-only differences multiply by `∏|a_t-b_t|`;
conditioning can amplify probability differences since
`dr'/dq = A(y)B(y)/P(y)²`. In log odds the observation simply adds
`log(A(y)/B(y))`, so it preserves the gap for the same observed token.

For `K_A+K_B` latent states a full belief propagates by `π T diag(e(y))`
followed by normalization. A scalar branch mass suffices for a universal
two-state reduction when states within each branch share emissions and
transition totals into each branch. Otherwise within-branch beliefs can
matter even with identical branch masses. Path-dependent continuous
states may require a distribution over histories. For unknown future
tokens, each possible token also advances the encoder cache separately.
One initial binary choice conveys at most one bit to the entire future;
fresh choices can contribute up to one bit each by the chain rule.
