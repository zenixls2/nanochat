# R61 E/F: adaptive tensor trains for probability filters

This is a proposed inference procedure. Fix the weights and the observed
prefix. In the [factorial filter](SRN-factor.md), let `N = K^F`, `A` be
the product transition, and `e(j) = E_t(j,y_t)` the **normalized** emission
likelihood. The exact local update from the stored distribution `q` is

    p = q A                 (use pi at the first position)
    x = p .* e
    c = sum x > 0
    a = x / c.

Compressing this update controls local numerical error. The exact filter
started from the original prior can already differ from `q`. Section F
accounts for that difference. TV means half the L1 distance of probabilities.

## E. Choose ranks against a probability budget

A tensor train (TT) stores `x(j) = G_1[j_1] ... G_F[j_F]` with matrix
sizes `r_{f-1} x r_f` and endpoint ranks one. Fix the axis order. For a
dense input reshape the current remainder to `(r_prev K) x K^(F-f)`.
Keep the first `r` left singular vectors as the next core and pass
`S_r V_r^T` onward. For an existing train first right-orthogonalize by
QR from the last site; then perform the same left sweep on core matrices,
absorbing the retained remainder into the next core. The untouched right
interface is isometric, so the local singular values measure global error.

For absolute Frobenius budget `b`, start with `remaining = b²`. At cut
`f = 1,...,F-1` take the smallest positive rank whose discarded squared
singular values sum to `d_f² <= remaining/(F-f)`. Subtract the actual
`d_f²` from `remaining`. Keep the last remainder intact. For one site
there is no truncation. Earlier discarded directions are orthogonal to
all later residuals, hence in exact arithmetic

    ||x - w||_2 <= sqrt(sum_f d_f²) = d.

Here the vector L2 norm equals tensor Frobenius norm. This greedy schedule
does not minimize storage. If a cap binds, charge the actual tail, check
the final certificate, and retry from the original input with larger ranks
or report failure if necessary. Never substitute the requested tolerance
for the measured error. Add any upstream L2 input error by triangle
inequality. In floating point these formulas alone are estimates: a rigorous
implementation needs validated error bounds, e.g. outward-rounded contraction
of `||x-w||²` using the difference train and a positive lower bound on `c`.

### Repairing a signed train

SVD can produce negative entries even for positive input. Positive total
mass alone is insufficient. For any nonnegative repair `u` with `s=sum u>0`,

    TV(a,u/s) <= (||x-u||_1 + |c-s|)/(2c) <= ||x-u||_1/c.

The first inequality follows by inserting `u/c`. Use the smaller of one
and the certified bound. Three useful choices:

* **Small dense oracle:** set `u=max(w,0)` entrywise. Clipping cannot
  increase distance to any nonnegative entry, so `||x-u||_1 <= sqrt(N)d`.
  For local TV target `0 < eta < 1`, choose `b=eta c_lower/sqrt(N)` with
  `0<c_lower<=c`; this also ensures positive repaired mass. Enumerating
  entries and refactoring the clipped tensor can cost exponential time.
* **Compact signed storage:** certify `w(j)>=-h` everywhere for `h>=0`.
  Always valid: `h=d` since `x>=0`; a proven floor `x>=m` improves this
  to `max(0,d-m)`. Use `u=w+h` (one constant rank-one term) and contract
  its mass. Then `||x-u||_1 <= sqrt(N)d + Nh`. With `h=d` choose
  `b=eta c_lower/(sqrt(N)+N)`. This can be very conservative. Do not
  truncate the repaired sum again without charging a new error.
* **Squared amplitudes:** if a train for `v=sqrt(x)` is available, round
  **that** to `w` with L2 error `d`, and store `u=w²` implicitly. For
  `d<sqrt(c)`, `w` is nonzero. With unit vectors `V=v/sqrt(c)` and
  `W=w/||w||`, Cauchy–Schwarz on `(V-W).*(V+W)` gives
  `TV(V²,W²) <= sqrt(1-<V,W>²) <= d/sqrt(c)`. The last step projects
  `v` onto the span of `w`. Thus `b=eta sqrt(c_lower)` suffices without
  a dimension factor. A generic transition mixes probabilities; applying
  it to amplitudes and squaring changes the model. Obtaining the next
  square root may itself require dense work.

If the mass check fails, reject the step. Strict positivity, when needed
for logs, follows by mixing the repaired probability with a fraction
`lambda>0` of uniform mass (`lambda<=1`); charge at most `lambda` extra TV.
For a signed vocabulary vector the dense clipping rule applies with `N`
replaced by vocabulary size and exact target mass one. Repairing only the
readout does not validate the recurrent belief.

### Where compression pays

With maximum stored rank `r`, storage and a mass contraction cost
`O(F K r²)`. A product transition transforms each physical index in
`O(F K² r²)` total and preserves the rank bound. An entrywise product
with a rank-`l` likelihood uses Kronecker cores of rank at most `R=r l`;
rounding costs `O(F K R³)` with `O(F K R²)` core storage. Squaring can
likewise square ranks. These costs exclude constructing the likelihood.

For R60 each token numerator is separable, and `Z` has a sum representation
of rank at most the vocabulary size. Its reciprocal need not have low
rank. For example, with two tokens choose numerator one and a separable
second numerator yielding `a_i b_j` across a balanced cut, with distinct
positive products on each side. Then `1/(1+a_i b_j)` is a column-scaled
Cauchy matrix of full cut rank. Dense TT-SVD already needs `N` inputs.
Sampled cross approximation alone supplies no global residual guarantee.
If `||e-e_hat||_infinity <= eps` is proved, then
`||p.*(e-e_hat)||_1 <= eps`; add this to the repair's L1 budget before
division by `c` (for a signed input to rounding use `h=d+eps`).
One may use `sum(p.*e_hat)-eps` as a lower bound when positive.

Exact TT ranks are the ranks of the corresponding unfoldings: each bond
factorizes its unfolding, and untruncated successive SVD attains them.
Product priors, product transitions and separable likelihoods stay rank
one. More generally, retaining all nonzero directions at every update
with exact operators gives exact filtering. Nonzero discarded tails
require a certificate even when the final normalized answer happens to
agree. There is no general polynomial bound on the required ranks.

## F. Error along an observed sequence

Let `D` bound TV between the previous exact and stored beliefs. Write
`rho = max_{i,j} TV(A[i,:],A[j,:])` (one is always safe). Prediction
contracts the error to `P=rho D` by the Markov contraction inequality;
use `P=0` at an exact initialization. For product transitions a coupling
of factor rows gives `rho <= 1-product_f(1-rho_f)`.

For predicted laws `p` (stored path) and `p*` (exact path), let `M=max e`.
For any event `S`, the posterior difference on `S` equals

    (p-p*) [ e .* (1_S - a*(S)) ] / c,

where `a*` is the exact posterior. The bracketed function has range width
at most `M`, so taking the supremum and adding the certified local TV
error `eta_t` gives the implementable recurrence

    D_t = min(1, eta_t + (M/c_lower) P).

Use an upper bound on `M` if needed. Without clipping at one, each local
error contributes its size times all subsequent `rho M/c_lower` factors.
A uniform factor `g<1` and local bound `eta` give
`D_t <= g^(t+1) D_initial + eta (1-g^(t+1))/(1-g)` from time zero.
Rare observations can make the bound vacuous; transition mixing alone
does not imply stable posterior error.

Before conditioning, the exact emission kernel maps prediction error to
at most `P` TV over tokens. Add any separate readout approximation and
repair error. If the resulting bound is `B` and the reported target
probability is `z>B`, absolute log-score error is at most
`-log(1-B/z)` by the singleton probability bound. Sum over the fixed
prefixes for sequence log likelihood. TV alone gives no finite such
guarantee when `z<=B`. These are forward guarantees; smoothing, EM counts
and retrained weights require additional analysis.

## Proposed small checks (unrun)

Use a future guarded NumPy float64 test with `default_rng(61)`, explicit
dense enumeration and `numpy.linalg.svd(full_matrices=False)`. Use `1e-10`
assertion slack for these diagnostics only. Review and extend integrity
coverage before execution; synthetic checks are not model scores.

1. Set `F=6,K=2`. Draw factor rows and priors uniform on `[0.1,1]`,
   normalize each row, and form dense Kronecker products. Multiply by six
   independent length-two likelihood vectors in `[0.2,1]`. Assert rank
   one at relative L2 tolerance `1e-12` and dense posterior agreement.
   Repeat with `e[i,j]=1/(1+2^i 3^j)` for `i,j=0,...,7`; check the middle
   unfolding against dense singular values and log rank versus tolerance.
2. For `x=(0.7,0.2,0.1,0)` inject `w=(0.71,0.2,0.1,-0.01)`.
   Compute `d` directly. Assert nonnegativity, mass one and both signed
   repair bounds. Round `sqrt(x)` reshaped `2 x 2` to rank one and check
   the amplitude bound. Reject an all-zero candidate with zero repaired mass.
3. Run 12 dense updates with the six factors, three token numerators
   built from independent `[0.1,1]` potentials, row-normalized over tokens,
   and observations `t mod 3`. In parallel round the stored path's local
   update with rank caps 1, 2 and 8 in separate runs. Check actual residual
   against accumulated tails, clipped local TV against its bound, and
   dense trajectory TV against `D_t` at every step. Record cap failures
   for `eta=1e-3`, including vacuous bounds. Repeat with identical transition
   rows to verify previous error disappears, then identity transitions
   and a rare likelihood `(1,1e-6,...,1e-6)` to exercise amplification.
