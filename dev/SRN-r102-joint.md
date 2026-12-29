# R102: reversible content and a positive joint address

Theory proposal. Keep the 32 signed residual coordinates for content.
Use the four components of `b` to address sources. If reversibility is
required across rounds, derive `b` from recoverable content each round.
If an independently evolving joint distribution is required, keep the
stochastic update and qualify the reversibility claim.

## What the address buys

In `nanochat/srn_compat.py::forward` the base path makes five causal
reads, with four intervening row-stochastic updates `b ← b T(r,o)`.
The content update `a=h+o; h'=a+ffn(a)` has no orthogonality guarantee.
For row vectors, the real-arithmetic source weight before normalization is

    exp(content score + lag bias) · (b A) cᵀ,    A = exp(tanh(theta))

with entrywise functions and the causal mask understood. Thus `b A` is a
positive query feature and `c` a positive key feature. Keep the ordinary
signed value vector. For simplex inputs the multiplier is a convex average
of entries of A, between `exp(-1)` and `exp(1)`. It adds at most one in
absolute logit units. This bound says nothing about the content score.
For the decoder cache, historical `c` comes from the committed rotated
key; current `c` is the source's round-local `b`. Preserve the fifth
pre-update commit and keep completed history fixed through the rounds.

Index `b` by `00,01,10,11`. With marginals `p=P(X=1), q=P(Y=1)` and
`d=b11-pq`, the joint equals the product of marginals plus
`d (1,-1,-1,1)`. At fixed `c` the correction to compatibility is exactly
`d (1,-1,-1,1) A cᵀ`. Two independent binary gates can miss this signal.
A four-way softmax retains it even if the address is recomputed; that
does not recover the trajectory of a separately carried belief.

## A reversible round

Split each token into two 16-vectors `(u,v)`. Let each conditioner see
only the unchanged half of the causal chunk, fixed history and round
parameters. For example, form `b=softmax(norm(v) W_b)` and compute a
causal read from v with the above addressing. Project the read to eight
angles per token. Write R for eight disjoint planar rotations:

    u' = R(alpha(v)) u
    v' = R(beta(u')) v

Here vectors inside rotations are columns. The second conditioner can
be a token-local FFN. In reverse, recompute beta from u', rotate v'
by negative beta, then recompute alpha from recovered v and undo the
first rotation. A full-width read depending on the half being rotated
breaks this argument. Normalization stays inside the conditioners.
History must remain available for inversion; cache eviction and the
final vocabulary projection are outside this claim.

Each substep preserves token norm and has triangular block Jacobian
with determinant one. In complex coordinates each pair is multiplied
by a phase `exp(i angle)`, a unitary operation for fixed angles. The
conditioned map is generally nonlinear and need not preserve distances
between examples. Conversely, an orthogonal map preserving the whole
probability simplex onto itself permutes its vertices. A stochastic T
can even have identical rows and erase all input dependence. Squaring
rotated amplitudes loses signs or phases; carrying `sqrt(b)` alone
through repeated measurement cannot justify a reversible mass update.

## Composition and stability

With frozen angles, products of rotations have spectral norm one and
inverse given by transposes in reverse order. For learned angles, use
the Euclidean norm over the chunk. On a domain with token norm at most
M, a substep changes the distance between two inputs by at most a
factor `1 + M L`, where L bounds the angle map's Lipschitz constant:
`||R(a)-R(b)||₂ ≤ ||a-b||₂` for a block of rotations. The same bound
holds for its inverse. Over all substeps the factor is bounded by
`exp(M sum L_s)`. This compares runs with identical external history.

For depth D, scale angles as `gamma_s tanh(f_s)` with `gamma_s=O(1/D)`
and uniformly bounded conditioner Lipschitz constants. Control projection
norms and include the normalization epsilon in that bound. Small angles
alone do not bound derivatives. This gives a depth-independent bound
under those assumptions, without guaranteeing exact floating-point
reconstruction. A carried `b T` instead contracts or preserves L1
distance for a common T; differing transitions add up to the maximum
row L1 difference between the two matrices at each step.

This design changes the learned graph and would require training. No
frozen-weight equivalence, speedup or quality result is claimed.
