# R64: When can routed histories merge?

This is a model construction and a closure argument. The distinction is
between routing a latent path and routing the distribution over paths.

## The all-future condition

Fix the observed prefix `h`. Two latent histories can share one state
with only their summed probability retained if they induce the same law
for **every finite continuation**. Equality is sufficient by addition of
path probabilities. It is necessary for a merge valid for arbitrary
incoming masses: put all the mass on either history in turn. Agreement
on the next prediction alone misses information that a later read can
recover. For example, two stored bits can emit the same delimiter now
and reveal different bits immediately afterward.

A convenient sufficient construction assigns each history a state `s`
and makes the joint law `B_h(x)[s,s']` of the next token and next state
depend only on `h,s`. Require `sum_x B_h(x) 1 = 1` rowwise. Then

    L_h(empty) = 1
    L_h(xw)    = B_h(x) L_{hx}(w)

gives the continuation probabilities by induction. A nonlinear network
can compute every row of B. Once the prefix and weights are fixed,
propagating unnormalized row mass `a -> a B_h(x)` is still linear.
Normalization after observing x is ordinary conditioning.

## A finite persistent slot

Augment the controller and site with one latent register
`s=(k,i,m)`, `m in {empty,1,...,M}`. Choose a fixed map `c` from tokens
to M keys, shared across paths and time. It can be learned and then
frozen. Here the compressed key itself is the entire stored payload.
One possible edge is:

    q       ~ Q(. | k,i)
    j       ~ R(. | i,q,m)
    x       ~ E(. | k,j)
    (l,u)   ~ T(. | k,i,j,x)
    write   ~ Bernoulli(g(k,i,m,q,j,x))
    m'       = c(x) if write else m
    s'       = (l,u,m')

Use normalized rows, including an explicit empty-slot read, and a gate
in `[0,1]`. Sum the product of these factors over internal draws to
obtain B. The read precedes the emission; only the subsequent write
sees x. With no write the slot survives even a controller or site
change. The exact filter keeps `K I (M+1)` joint masses. Replacing this
joint distribution by separate marginals loses query–slot correlations.

Compression defines which distinctions the slot can preserve. If two
tokens collide under c, their identities cannot be recovered from this
slot alone. Other state coordinates may still distinguish them. This
construction is exact for its specified model; compressing an existing
full-token memory preserves its law only if discarded distinctions are
irrelevant to all future predictions. Unlike the observed-prefix table
in [persistent memory](SRN-persistent.md), a latent write decision makes
slot contents uncertain even given the entire observed prefix.

## Latent queries versus belief-dependent routing

For a normalized joint belief b, the aggregate query frequency is
`sum_s b[s] Q(q | k,i)`. It varies with the evidence even though each
path uses a fixed query law. Nonlinear scoring of `(q,m)` and repeated
latent reads retain this property. A change in query frequency alone
does not establish belief-dependent computation.

In contrast, let a shared router choose a read depth from the entropy
of b, as a variant of [adaptive inference](SRN-adaptive.md). Now the
update is `F_x(b) = b B_{h,b}(x)`. For example, choose depth zero at
point masses and depth one at a uniform two-state belief. If depth zero
always emits A and depth one always emits B, routing the mixture emits
B while mixing the separately routed predictions emits A. No fixed
two-state edge at that prefix implements this rule for all input beliefs.
In general the relevant check is affinity of the **combined** update;
a nonlinear gate can cancel out when its experts agree.

The shared policy still defines a causal predictor: compute b from the
prefix, choose the edge once, then condition and repeat. Paths sharing
the same state **within that common run** can still merge. What fails
in the example is independent propagation and later addition of groups
that each recomputed their own policy. For an observed sequence one can
cache the chosen edges and smooth under those edges. If the router
depends on the fitted weights through b, treating the cache as constant
omits that dependence in training. The usual fixed-edge EM improvement
argument therefore needs a separate justification.
