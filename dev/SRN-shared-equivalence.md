# R67: When does a common variable preserve predictions?

Theory and proposed diagnostics only. Following [R66](SRN-binding.md),
compare a pair of 16-way states with `(A,B,C)` of sizes `4 × 4 × 16`,
where both branches see the **same** C. Keep the full joint belief unless
explicitly testing a projection. Both layouts have 256 atoms. Reshaping
alone saves no states and imposes no conditional independence.

## Observable equivalence

Fix the forecasting protocol, including depth marginalization and memory
updates. Let `u` contain all decoder-visible context outside the latent
state (e.g. previous token). For a row belief b and joint emission/transition
matrices `K_u(x)`, define

    f_u(empty) = 1                         (column of ones)
    f_u(xw)    = K_u(x) f_{update(u,x)}(w)
    p(w|b,u)   = b f_u(w).

Include any path-dependent memory in the state. Two beliefs at the same u
are equivalent iff their difference annihilates every such column. A
summary T is lossless on reachable beliefs iff every fiber of T at fixed
u lies inside one equivalence class: necessity follows from a common
decoder, sufficiency by choosing any representative for its forecast.
For recurrent use, also require an implementable update of the summary
after each positive-probability observation. The equivalence classes
themselves admit this update by `p(w|x)=p(xw)/p(x)`.

For a proposed row-stochastic encoding L from old atoms to new atoms
and a specified new kernel, the exact test is

    b [f_old,u(w) - L f_new,u(w)] = 0

for all reachable `(b,u)` and words w. `K_old,u(x)L = L K_new,u(x)`
is sufficient by telescoping. It is stronger than matching observable
laws. For finite contexts, start each context's span with the stacked
ones and repeatedly prepend each block-diagonal pair of kernels to the
successor span until no span grows. Test `[b,-bL]` on those bases.
Checking only next-token rows or unconditioned powers misses differences
exposed by later evidence.

For example, retaining only `p(a,c), p(b,c)` loses within-c association.
On the full simplex this summary suffices exactly when, for every u,w,c,
the table `f_u(w)[a,b,c]` has zero rectangular mixed differences. A
diagonal versus crossed pair with equal masses proves necessity; additive
tables `g(a,c)+h(b,c)` prove sufficiency by summation. This concerns
word probabilities, including normalization, even when logits add.

## Information budget

All logarithms are base two. A sampled triple carries at most
`H(C)+H(A,B|C) ≤ 4+2+2 = 8` bits. Each local view `(A,C)` or `(B,C)`
has at most six bits; their mutual information is
`H(C)+I(A;B|C)`, exactly `H(C)` under conditional independence.
The common channel alone carries at most four bits per draw. A full
posterior has 255 free scalars; the conditionally independent family
has `15 + 16(3+3) = 111`. Its forward KL projection keeps both local
marginals and costs `I(A;B|C)` bits, by expanding the log ratio to
`p(c)p(a|c)p(b|c)`. With the same continuation kernel this bounds
the resulting word KL from above by data processing, for one projection.
Repeated filtering and projection require separate analysis.

For two 16-way observables X,Y generated independently given C at fixed
context, `I(X;Y) ≤ H(C) ≤ 4`. Exact mixture representation requires
nonnegative rank at most 16, sufficient with unrestricted branch laws
by normalizing each nonnegative outer product. Every 16-by-16 law meets
this bound via `C=X`; tied transitions or restricted decoders may still
fail. For deterministic lossless **local** recovery of X from `(A,C)`
and Y from `(B,C)`, each c instead covers at most four X and four Y
values. Full Cartesian support exhausts all 16 rectangles of size 4-by-4;
grouping each index by its high two bits and sharing both groups achieves
this packing. It leaves no spare atoms for an independent relation.

These bounds concern draws. A real-valued belief, prefix store or direct
context input can transmit additional information. For uniform K-way
binding labels R independent of the matched suffix U, recovery through
one C alone with error e requires, by Fano,

    log K - h₂(e) - e log(K-1) ≤ I(R;C|U) ≤ 4.

Here K ≥ 2 and h₂ is binary entropy. Report the actual conditioning and
channel; a decoder reading the posterior vector need not obey that cap.

## Paired counterfactuals

Use held-out prefix pairs `h+,h-` with identical token counts, suffix,
query and lag, swapping only the key–destination assignment. Balance
orientation and candidate order. Refilter each full prefix with fixed
weights. Let y+,y- be the respective correct alternatives, scored as
disjoint continuations with a common termination rule. Define

    m_s = log p(y+|h_s) - log p(y-|h_s)
    signed margin = (m_+ - m_-)/2
    both correct  = 1[m_+ > 0 and m_- < 0]
    swap cost     = mean_s log [p(y_s|h_s) / p(y_s|h_-s)].

Swap cost equals the signed margin for this pair. Report it once in
bits per pair-averaged target, alongside both-correct rate (ties fail),
correct-target NLL and next-token TV `½ ||p_+ - p_-||₁`. TV measures
sensitivity without direction. Include irrelevant swaps preserving the
answer to estimate nonspecific sensitivity. Report support failures
explicitly, paired uncertainty clustered by source template, and curves
by lag and forced depth alongside the fitted depth mixture.

At the query boundary separately replace `p_s(c)` with `p_-s(c)` while
keeping `p_s(a,b|c)` and all other inputs fixed; require common support.
Also project away `I(A;B|C)` as above. Report the paired drop in signed
margin and change in NLL for each intervention. The first probes use of
common mass, the second residual association; either can create unreachable
beliefs. Neither identifies the training mechanism. Compare against a
bijective relabeling with kernels transported exactly (zero forecast
change), then matched learned controls varying coupling and readout
separately. Keep state count, training data, compute and parameter budgets
visible. Finite paired tests can falsify equivalence, never certify it
for all continuations.
