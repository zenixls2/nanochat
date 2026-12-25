# Conditional emissions for the categorical SRN

Design and proofs. See [R15–17](SRN.md) for measurements and online deviations.

## R08–09: isolate the obstruction

Write h for the observed prefix before y, d for site count, V for vocabulary
size and a_i(h) for the predictive site marginal after summing controllers.
The current code in `nanochat/srn.py` gives P(h,:) = a(h) B. Therefore:

* Every row lies in conv(rows B). Each token probability lies between the
  smallest and largest entries in its column.
* For any collection of prefixes, ordinary rank and nonnegative rank are
  at most d, and affine dimension is at most d-1.
* Any new transition, loop or deeper controller that ends with this same
  interface obeys all three bounds. A low numerical rank on actual data
  could also reflect weak use of sites. Algebra alone cannot diagnose BPB.

## R10–11: multiply evidence inside each conditional distribution

Let c_r(h) be a categorical observation of the prefix only. Start with two
addresses: for previous BPE id x in 0..1023 take floor(x/32) and x mod 32.
These are invertible together. Use the row-start BOS convention of the
pilot; reserve separate addresses if BOS lies outside that range. Raw ID
coordinates have no semantic privilege. Control for a fixed random ID
permutation. Later channels may read earlier positions.

Use positive factors B[i,v] and G_r[c,v]. Define

    D_h(v) = product_r G_r[c_r(h),v]
    Z_hi   = sum_v B[i,v] D_h(v)
    E_hi(v)= B[i,v] D_h(v) / Z_hi
    P(v|h) = sum_i a_i(h) E_hi(v).

Constant gates exactly recover the original model. The odds of u vs v in
a site multiply by D_h(u)/D_h(v). For example B=(.4,.6) and D=(9,1) give
P(first)=6/7, exceeding .4 even with one site. Each site must normalize
**before** mixing; normalizing after mixing changes the effective state prior.

### Strict separation at the R06 vocabulary size

Index output tokens by (p,q) in {0,...,31}². Set every B row uniform,
G_1[a,(p,q)] = 1 + s [a=p], G_2[b,(p,q)] = 1 + s [b=q], s>0.
For the 1024 distinct preceding tokens, the prediction matrix is

    P = M ⊗ M,   M = (ones(32,32) + s I)/(32+s).

M has eigenvalues 1 and s/(32+s) with multiplicities 1 and 31.
Thus rank(P)=1024 even with d=1, independent of the latent prior.
This is an existence proof with finite positive parameters. No identity
pattern is installed in training. The example is a copy distribution:
high rank alone establishes neither linguistic ability nor long memory.

For C distinct address tuples the new bound is min(V, C d). With only
one previous-token address pair the same hull limitation remains among
histories sharing that token. Moreover, for one site log odds are additive
in the addresses. Arbitrary interactions are not representable. Distinguish
ordinary probability rank from log-odds rank and effective numerical rank.

### Breaking the same-last-token bound with a causal trace

For a stronger variant, let c(x) be a fixed binary coordinate of the
input token ID. Update a scalar from past observations only:

    r_1=0,  r_{t+1}=(r_t+c(y_t))/2.
    D_trace(v) = H[0,v]^(1-r_t) H[1,v]^r_t.

This uses two learned positive rows and is compatible with additional gates.
For V=1024 take all 10-bit histories followed by the same final token.
There are 1024 distinct r values at the next prediction (the history is
encoded in reverse binary order). Set one site uniform, other gates
constant, H[0,v]=1 and H[1,v]=exp(lambda v), lambda nonzero. Before row
normalization the matrix is proportional to exp(lambda r_h)^v, v=0..1023,
a Vandermonde matrix with distinct nodes. Its rank remains 1024 after
normalization. This time even the final token is held fixed. Only 2048
extra entries are needed for the trace alone. A bit is a diagnostic,
not a learned semantic partition. Effects decay exponentially, conditioning
can be extremely poor and finite precision can erase older distinctions.
This construction does not imply lossless storage of arbitrary prefixes.

## R12: causal likelihood and exact smoothing

Keep A[ki,lj]=T[k,i,j]S[j,k,l]. With h_t=(BOS,y_1,...,y_{t-1}),

    p(z,y) = pi[z_1] product_t E_{h_t,i_t}(y_t)
                       product_{t<n} A[z_t,z_{t+1}].

This is normalized by sequential sampling. Conditioned on observed y the
gates are known; the hidden chain still has pairwise factors. Substitute
E_{h_t,i}(y_t) for B[i,y_t] in both scaled recursions in SRN.md. Filtering
uses only past data. Smoothing uses the entire training row. Never use a
smoothed posterior for held-out prediction. For an unobserved future token
retain the joint with its address history; merging different histories based
only on their site marginals would generally change future predictions.

## R13–14: generalized EM with a closed-form ascent step

Write theta for log factors, f_j(i,h,v) for the indicator of a particular
factor entry, and L=1+number of gates. Exactly L indicators fire per triple.
Hold gamma_ti = sum_k p(z_t=(k,i)|y) fixed throughout the M-step. Then

    Q = sum_ti gamma_ti [theta · f(i,h_t,y_t) - log Z_{h_t,i}].
    N_j = sum_ti gamma_ti f_j(i,h_t,y_t)
    M_j = sum_ti gamma_ti sum_v E_{h_t,i}(v) f_j(i,h_t,v).

Q is concave with Hessian the negative weighted sum of feature covariances.
The equations N=M are coupled. Plain row-count normalization omits the
partition terms. Use generalized iterative scaling instead. For simultaneous
log-factor increments u, log x <= x-1 and convexity of exp give

    log(Z_new/Z_old) <= E_old[exp(u · f)] - 1
                      <= sum_j E_old[f_j] (exp(L u_j)-1)/L.
    Q_new-Q_old >= sum_j {N_j u_j - M_j (exp(L u_j)-1)/L}.

The lower bound touches zero at u=0. Each coordinate is maximized at
u_j=log(N_j/M_j)/L for positive totals. To keep finite factors use

    u_j = log((N_j+delta)/(M_j+delta))/L,  delta>0.

This lies between zero and the maximizer (including the limiting case
N_j=0); for a completely unused coordinate it is zero. Concavity of each
bound term therefore still guarantees ascent. This damping is distinct
from fitting independent Dirichlet rows. Recompute M after each inner step.
Row rescaling of factors leaves E invariant. For unpenalized full-batch EM
use ML normalization for pi,T,S, retaining unused rows. A single scaling
step suffices for nondecreasing observed likelihood under exact arithmetic.
This is not a closed-form global M-step. Online batches, floating point and
changing address assignments require separate checks. No backpropagation
through the recurrence is needed.

For the trace replace indicators by nonnegative features 1-r_t and r_t
at the observed vocabulary coordinate. They sum to one, so the same
convexity argument holds with one extra factor in L. Weight observed and
model counts by these fractions. Keep the trace rule fixed during EM.
Distinct trace values may require a separate normalization per position;
tile over positions in that case.

## Feasible implementation and falsification

Group equal address tuples c, let W_ci=sum_{t:c(t)=c} gamma_ti. For a block
of tuples, form D[c,v] and compute

    Z = D B^T,   R = W / Z                  (elementwise division)
    M_B = B .* (R^T D)
    M_tuple = D .* (R B).

Sum M_tuple by each gate address for M_G. Scatter observed counts by
site and by address. For prediction use D .* ((a / Z) B). Never allocate
a time × sites × vocabulary tensor. Recompute Z whenever weights change.
Use stable log-domain normalization or checked rescaling for extreme ratios.
Cost per inner sweep is O(C d V) plus grouping, with tiled working space
O(tile × (V+d)) beyond parameters, statistics and chain messages. The R06
pair adds 65,536 weights; removing the rank bound has a real compute cost.

R15 should compare frozen baseline, refitted baseline, parameter-matched
baseline, gates alone, one-prefix and delayed-prefix gates. Use the same
training rows, validation bytes and seeds. Before scoring check exhaustive
tiny-path likelihoods, both count formulas, constant-gate parity, causal
prefix invariance, and full-batch ascent. Report BPB, effective probability
rank, site utilization, latency and memory. Also measure the fraction of
observed targets exceeding the **current** B column maximum (row-normalized
B under a fixed gauge), and conditional BPB changes on identical final-token
prefixes after scrambling older context. The column diagnostic depends on
factor gauge; full matrix rank and BPB do not.

Reference: Darroch & Ratcliff (1972), [Generalized Iterative Scaling for
Log-Linear Models](https://doi.org/10.1214/aoms/1177692379).
