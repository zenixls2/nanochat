# R66 diagnostic: what the product assumption attenuates

Flattening a 16x16 joint belief to length 256 is a bijection. R61 already
retains this full joint; its restriction is the learned operator and
readout. For P=A kron B and row contrast d=(e_i-e_j) kron (e_k-e_l)/2,
the positive and negative parts have mass one and identical marginals.
For TV defined as half the L1 norm,

    TV(d P^n) = TV((e_i-e_j) A^n) TV((e_k-e_l) B^n).

Thus the maximum over 120x120 such pair swaps is the product of the two
single-coordinate Dobrushin coefficients at that step. This does not
say that the slowest mode of P decays faster than both marginal modes.
For the shared geometric depth T, an eigenvalue xy maps to
rho xy/(1-(1-rho)xy), not the product of independently mapped eigenvalues.

`nano_research.py binding-audit` on pinned R61: normalized FP64 weights,
project zero marginals after each step, compare both kernels with MLX.

| steps | A | B | pair | A geometric | B geometric | pair geometric |
|---:|---:|---:|---:|---:|---:|---:|
|1|.70863|.84736|.60046|.53235|.54938|.35066|
|2|.47398|.52125|.24706|.26749|.23314|.08961|
|4|.21204|.13101|.02778|.06753|.02484|.003522|
|8|.04243|.007212|.0003060|.004304|.0002587|4.911e-6|
|16|.001699|2.177e-5|3.700e-8|1.748e-5|2.801e-8|9.529e-12|

Only unobserved latent transport, no new evidence. Emission has another
restriction: at fixed previous token each per-state log odds vs a
reference symbol is a constant plus f(i)+g(j); its mixed difference
vanishes. This restriction is on the individual emission rows, not on
the mixture after filtering.

Control example: two bits independently flipped with probability 1/2
erase parity. Flipping both with the same fair coin preserves parity
forever despite identical marginal kernels. A flat tensor can represent
both. A sum of two products can too. A decisive comparison would match
state count, emission, training and parameter budgets while changing
coupling, separately testing the extra geometric depth.
