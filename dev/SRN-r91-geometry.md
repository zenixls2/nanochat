# R91: residual memory and rotation

Write one proposed update of a 32-dimensional residual as

    x⁺ = a Q x + F(x, s).

The scalar `a` controls carry independently of the write amplitude
inside `F`. Increasing retention need not shrink the new write. With
`Q = I` this is scalar memory alone; `a = 1` recovers an identity skip.
Independence of the parameters does not imply independence of the
signals: the write can reinforce or cancel the carry.

Split the coordinates into 16 disjoint pairs. For each pair use the
Cayley transform of `t J`, where `J(u,v) = (-v,u)`:

    Q(t) = (I − t J)⁻¹ (I + t J)
         = [(1 − t²) I + 2t J] / (1 + t²).

This rotates by `2 atan(t)`, with identity at zero. Each block has
determinant one and preserves length. Fixed pairs can accumulate phase
but cannot exchange energy between pairs. A finite parameter misses
the half-turn in one step.

## What survives through depth?

Holding coefficients fixed, the direct skip and its transpose scale
every Euclidean norm by `|a|`. Across rounds the skip-only factor is
`∏ |a_d|`; angles add within each pair. Unit carry preserves norms on
this path. Persistent attenuation still causes decay, and unrestricted
gain permits growth. Even unit carry allows aligned writes to accumulate.

For state-independent coefficients and fixed auxiliary state `s`,
the local Jacobian is `A = a Q + D_x F`. With `L = ‖D_x F‖₂`,

    max(0, |a| − L) ≤ σ_min(A) ≤ σ_max(A) ≤ |a| + L.

At unit carry, `F = −Qx` erases the derivative and `F = Qx` doubles
it. State-dependent coefficients add `(Qx) Da[h] + a DQ[h] x` on a
perturbation `h`. A joint recurrence also includes derivatives through
the other state and its update. Thus skip geometry alone guarantees
neither invertibility nor stable gradients for the full unrolled model.
