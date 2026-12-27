# R79 — one vocabulary projection for a dynamic mixture

For \(K\in\{2,4,8\}\), keep the [R78 filter](SRN-r78.md) and restrict
the emissions. From the observed prefix compute one tied projection
\(\ell=g_{x\bmod16}+(hO)E^\top\), transition \(A\) by row softmax,
and \(q=p_{\rm prev}A\). Learn a positive vocabulary table
\(C_{vi}=\exp c_{vi}\). Each state tilts the same dynamic base:

    b = softmax(ℓ)                  Z = Cᵀ b
    B_i(v) = b_v C_vi / Z_i        u_i = q_i / Z_i
    P(v) = b_v (C u)_v             p_i = u_i C_yi / (C u)_y

Here b and u are columns in the matrix products. Since
\(b^\top C u=Z^\top u=1\), prediction is exactly normalized. Only after
scoring or sampling y may its posterior p enter the next step. Training
needs just row y for the final contraction. Compute log Z by log-sum-exp
of log b plus c, and log P(y) by log-sum-exp over states. Zero c recovers
the base; identical columns give no immediate gate-learning signal.
Unlike independent R78 projections, the difference between two states'
log odds for any fixed token pair is constant across prefixes.

| K | Dense width-d vocabulary projections | Z reductions | Transition entries |
|---|---:|---:|---:|
| 2 | 1 | 2 | 4 |
| 4 | 1 | 4 | 16 |
| 8 | 1 | 8 | 64 |

The head costs \(O(Vd+VK+dK^2)\) with a dense transition predictor
(excluding the shared O transform), plus a \(VK\) table. Stream vocabulary
tiles to avoid saving a positions × V × K tensor. Full prediction adds
one more \(VK\) contraction. Bandwidth can dominate; this is a work bound.

## Exact reverse pass

For sequence negative log likelihood, let a be the incoming derivative
from later losses with respect to p (zero at sequence end). Differentiating
the posterior softmax and the negative log evidence gives

    r_i = ∂L/∂log(q_i B_i(y)) = p_i (a_i − ⟨a,p⟩ − 1)
    ∂L/∂c_vi = r_i (1[v=y] − B_i(v))
    ∂L/∂ℓ_v  = −1[v=y] − b_v [C (r / Z)]_v

The last line sums the column gradients using Σr = −1. Accumulate table
gradients across positions and backpropagate ℓ through the shared weights,
including tied E. For positive q set \(s_i=r_i/q_i\). The incoming
derivative for the preceding posterior is \(A s\); transition row j's
logit gradient is \(p_{\rm prev,j} A_{ji}(s_i-(A s)_j)\).
For independent mixing \(q=\mathrm{softmax}(w)\) with no posterior reuse,
this reduces to \(∂L/∂w=q-p\). Detaching a recurrent posterior generally
changes the sequence gradient.

## When a continuous state suffices

The belief already uses K−1 continuous coordinates (1, 3, 7). Together
with the causal encoder cache it predicts every continuation if transitions
and emissions depend on history only through that cache and the modeled
state, and the cache updates deterministically on observed tokens. The
belief alone suffices only if it also determines all relevant cache effects.

A continuous latent variable admits an exact finite filter when a finite
parameterized belief family contains the initial law, is closed under
prediction and normalized observation updates, and permits exact predictive
integrals. More generally, histories mapped to one state must agree on all
future string probabilities and remain equivalent after each supported
token. A posterior mean rarely meets this condition. Retaining the R78
parallel scan additionally requires fixed-size interval summaries closed
under associative composition; a continuous recurrent update alone gives
no such guarantee.
