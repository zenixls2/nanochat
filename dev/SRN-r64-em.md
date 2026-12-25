# R64: exact EM for a finite memory slot

Let the hidden pair before token t be site i in 1..N and slot content r
in 1..R, initially drawn from P[i,r]. Emit v = y_t from B[i,:]. Then,
if t < T, draw an action from G[i,v,:] with probabilities h_i, w_i, d_i
for hold, write and read (suppressing v). The next pair (j,s) has law

    A_v(i,r;j,s) = h_i [j=i][s=r]
                 + w_i [j=i] K[v,s]
                 + d_i [s=r] Q[r,j].

Brackets denote indicators. K writes a fresh slot value; Q decodes the
stored value into a fresh site. All categorical rows sum to one. The
router sees the emitted token, so its choice affects future predictions.
The joint path probability multiplies P by the T emissions and T−1
selected action terms. Summing a terminal action would give one; omit it.

## Scaled forward and backward passes

Let a_t be the predictive distribution of the pair given earlier tokens,
starting at a_1 = P. At each position compute

    c_t    = sum_ir a_t[i,r] B[i,v]
    f[i,r] = a_t[i,r] B[i,v] / c_t
    F_i    = sum_r f[i,r]
    D_r    = sum_i f[i,r] d_i

    a_{t+1}[j,s] = f[j,s] h_j + F_j w_j K[v,s] + D_s Q[s,j].

The log likelihood is sum_t log c_t. Assume positive sequence probability.
Let b_t[i,r] be the likelihood of tokens after t given the current pair
and observations through t, divided by the product of later c's. Set
b_T = 1 everywhere. For t < T, using the router at t, compute

    L[j,s] = B[j,y_{t+1}] b_{t+1}[j,s] / c_{t+1}
    U_i    = sum_s K[v,s] L[i,s]
    V_r    = sum_j Q[r,j] L[j,r]
    b_t[i,r] = h_i L[i,r] + w_i U_i + d_i V_r.

Thus gamma_t[i,r] = f[i,r] b_t[i,r] is the smoothed pair posterior.
The pair must remain joint: a read generally correlates site and slot.

## Expected counts and maximization

For each nonterminal t the posterior masses of individual action edges are

    hold  (i,r) -> (i,r): f[i,r] h_i L[i,r]
    write (i,r) -> (i,s): f[i,r] w_i K[v,s] L[i,s]
    read  (i,r) -> (j,r): f[i,r] d_i Q[r,j] L[j,r].

Their sum from each source equals gamma_t[i,r]. In particular, an
unchanged pair can receive credit through all three actions. Accumulate
the following increments across independent sequences under old parameters:

    C_P[i,r]   += gamma_1[i,r]                      once per sequence
    C_B[i,v]   += sum_r gamma_t[i,r]                every token

    C_G[i,v,H] += h_i sum_r f[i,r] L[i,r]           t < T only below
    C_G[i,v,W] += F_i w_i U_i
    C_G[i,v,D] += d_i sum_r f[i,r] V_r
    C_K[v,s]   += K[v,s] sum_i F_i w_i L[i,s]
    C_Q[r,j]   += D_r Q[r,j] L[j,r].

The K and Q increments sum to the respective write and read masses.
The expected complete log likelihood is the sum over tables X of
`sum_entries C_X log X`. Normalize C_P globally and every other table
over its last index; retain old rows with zero exposure. This is exact
tabular ML EM. Both passes and count accumulation cost O(TNR) arithmetic
plus table initialization and normalization. Store O(TNR) forward values
and O(NR) backward workspace, excluding parameters and counts.

For a prefix-dependent emission replace B at each occurrence by the
corresponding normalized emission at that position. For product gates,
use the [R60 objective](SRN-factor-em.md) with site weights summed over r;
simple B count normalization generally ceases to maximize it.

## Soft low-rank maps

K and Q already allow soft draws. To bound their nonnegative rank, take
either map X and write X[a,b] = sum_z U[a,z] V[z,b] with stochastic
factors and a small intermediate alphabet. Here U,V are local factor
names. Augment each use of X with its intermediate draw. Split its counts
using old parameters:

    M[a,z,b] = C_X[a,b] U[a,z] V[z,b] / X[a,b].

Skip zero-count entries. Normalize sum_b M by row a for U and sum_a M
by row z for V. This gives exact EM for the augmented model. Pool counts
before normalization for identical tied categorical rows.

Alternatively let X[a,:] = softmax(S[a,:]) with S = E F^T. This limits
logit rank. The same pair posterior and C_X apply, with logit gradient
`C_X[a,b] - sum_c C_X[a,c] X[a,b]`. Optimize the frozen count objective
jointly for shared embeddings; a step that increases it gives generalized
EM. Neither parameterization requires replacing r by a mean embedding.
Such a replacement generally changes the predictive law.

## Identifiability

Independent permutations of sites and slot labels preserve likelihood
when all affected tables are relabeled. Action overlap alone does not
prove ambiguity: if A were known, off-diagonal slot moves isolate writes,
and off-diagonal site moves isolate reads. For R,N ≥ 2, summing
`A_v(i,r;i,s)` over s, choosing a source r different from each s,
recovers w_i. For reads at fixed v the observed off-diagonal products
are `d_i Q[r,j]` for i different from j. With N ≥ 3 and positive entries,
two sources can share a third destination, giving ratios of d's; Q row
normalization fixes their scale. Hold follows by subtraction. This
argument assumes labeled transition kernels; tokens alone need not
identify those kernels.

For example, with no reads the slot is invisible and only the sum of
hold and write matters. With identical Q rows, writes cannot change
future site predictions. If all B rows coincide, the token likelihood
ignores every transition. Rare reads or nearly equal decoder rows can
therefore leave little information about K. Factor models add symmetries:
intermediate labels can permute, and invertible basis changes
`E -> E M, F -> F M^{-T}` preserve logits. Softmax also discards row
offsets. Compare predictive distributions and induced maps across fits
after label alignment; individual embedding coordinates have no unique
interpretation.
