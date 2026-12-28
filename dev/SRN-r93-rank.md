# R93: Does broader memory improve selective recall?

[R92](SRN-r92.md) ended with 87.8% of centered graph-query memory
variance in one direction. From D1 to D4 the four-hop swap effect grew,
but the swap/irrelevant ratio fell from 1.73 to 1.53. These observations
motivate two separate hypotheses: later writes concentrate variance, and
that concentration limits discrimination. Only the first can be assessed
from the memory spectrum. This note proposes a study; no new runs.

## A penalty on the state after writing

Keep R92's `m' = m + w`, `w = sigmoid(b) ⊙ v`, with the same attention,
initial log radius and four reads. At each depth stack the post-write
states `s = (m' − c_next)/4` from n valid training positions as rows of S.
Center across positions independently at each depth:

    X = S − 1 mean_rows(S)
    C = XᵀX/n,   T = tr C,   Q = sum_ij C_ij²
    PR = T²/Q = (sum_j σ_j²)² / sum_j σ_j⁴

Here σ are singular values of X. The shared center cancels. Pooling depths
could count deterministic depth offsets as diversity. For T > 0,
`1 ≤ PR ≤ rank(X) ≤ min(4,n−1)` by Cauchy–Schwarz. R92's stable rank
is `T/λ_max(C)`, a lower bound on PR. With leading share p = .878,
the remaining mass can concentrate or split equally, giving D4 PR between
`1/(p²+(1−p)²)` and `1/(p²+(1−p)²/3)`, about 1.27–1.29.

Proposed training loss: mean token NLL in nats plus β times the mean
over D1–D4 of

    P = (4Q/T² − 1)/3 = 4 ||C/T − I/4||_F² / 3.

This normalized inverse participation penalty is zero at isotropy and one
at rank one. Accumulate the 4×4 products in FP32. Below a predeclared
positive trace floor, use a constant penalty of one, flag the batch and
report PR as undefined at zero. Clamp the denominator before branching.
Avoid treating vanishing variance as perfect isotropy. Use batches with
n well above four. Batch statistics enter only the training loss, never
the causal forward pass, cache, evaluation likelihood or graph inputs.

Above the floor,

    ∂P/∂X = 16 X (C − (Q/T) I) / (3 n T²).

Gradient descent shrinks singular directions with variance above Q/T
and expands smaller nonzero ones. The gradient is orthogonal to X in
the Frobenius inner product by scale invariance. A missing direction gets
zero direct gradient; even exact rank one is stationary. Preserve R92's
seeded innovations. Track trace and individual eigenvalues: PR can rise
by suppressing a useful channel or adding independent nuisance variance.

## What does an additive write preserve?

Use centered incoming memory X and centered increments W in the same
units (`w/4` before centering). Let Y = X + W. Then

    C_Y = C_X + C_W + (XᵀW + WᵀX)/n.

If `W = aX` for one scalar a, PR stays fixed except at cancellation
`a = −1`. If each row has its own scalar, this conclusion fails. For
an uncentered state, `m' = (1+a)m` preserves its line, yet varying a
can change the centered covariance. Likewise `m·w = 0` increases squared
norm by `||w||²` but says little about rank. A fixed 90° rotation J
in each coordinate plane gives `w = Jm`; `I+J` is scaled orthogonal,
so PR is unchanged.

A stronger case is `XᵀW = 0` with write covariance `t uuᵀ`, u a unit
eigenvector of C_X with eigenvalue λ. Now

    PR(Y) = (T+t)² / (Q + 2λt + t²).

At zero write variance the derivative has sign `Q − Tλ`. Adding variance
to the leading mode cannot help; adding it to an empty mode helps until
`t = Q/T`, then dominance shifts to the new mode. Thus record both the
cross term and write energy in the incoming eigenbasis. For a direct
geometric diagnostic also split each raw write along the raw incoming
memory and perpendicular to it, assigning the entire write to the
perpendicular component at zero. Report component energies and signed
`m·w`, separately by depth. Keep this diagnostic out of the model.

## Controlled separation

Compare matched fresh β = 0 and positive-β fits with identical initialization,
token order, optimizer, training budget and paired seeds. Fix β before
held-out evaluation. Evaluate frozen checkpoints first. Keep graph edits
and answer labels out of the covariance loss. Report language BPB,
training cost and spectra on both natural text and graph queries.

1. Reproduce the [R92 query statistic](../scripts/srn_r92_pairs.py):
   within each quartet compare base to swap and base to irrelevant at
   the same query. For each depth and hop count report mean per-example
   RMS change in s for both edits, their paired difference and ratio of
   means. Flag a near-zero denominator. Repeat for the directional stream.
2. Control edit size separately. Construct two disjoint equal-length
   graph paths with distinct endpoints. Swap two destination tokens so
   one path's answer changes and the other stays fixed (use a spare
   disconnected edge as swap partner). Ask about each path on both
   versions of the same graph. Verify reachability, answer change and
   invariance by construction. Counterbalance which path receives the
   edit, edge order, distance to query and token identities. The identical
   prefix edit now serves as relevant and irrelevant under different
   queries. Keep this evaluation separate from the historical quartets.
3. For each query use the same pre/post pair of candidate answers a,b
   from the affected path. Measure the signed shift in full-vocabulary
   `log p(b) − log p(a)` toward the changed answer. Subtract the shift
   under the unaffected query to control for generic token preference.
   Also report absolute irrelevant shifts, unaffected correct-answer
   NLL and strict graph accuracy; signed nuisance effects can cancel.
4. Compare the change in paired separation between arms, with uncertainty
   clustered by independent graph family and results by seed. Preselect
   D4 four-hop as primary; expose all depths and hops. Separate any later
   supervised adaptation from frozen results.

Higher PR alone supports broader variance. Evidence for useful selection
requires improved controlled answer separation with preserved unaffected
performance. Even concordant gains leave open mediation through the
directional stream because training updates shared weights.
