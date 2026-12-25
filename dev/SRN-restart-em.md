# Exact EM counts for an eight-step restart emission

## One prediction, two site indices

Fix the observed prefix h. The controller-site HMM supplies a predictive
distribution a(k,i). Given the incoming site i, start an auxiliary walk at
X_0 = i. At each of eight steps independently choose a branch:

* Restart with probability rho: set X_s = i, whatever X_{s-1} was.
* Carry with probability c = 1 - rho: draw X_s from Q[X_{s-1},:].

Q is row stochastic and the parameters stay fixed throughout the walk.
The rows of K_s index the original site, so

    K_0 = I
    K_{s+1} = c K_s Q + rho I
    K_s[i,j] = Pr(X_s = j | X_0 = i).

Every row sums to one by induction. At j = X_8 use the [R15 conditional
emission](SRN-emission.md), with prefix gates D_h and base factors B:

    E_hj(v) = B[j,v] D_h(v) / sum_u B[j,u] D_h(u)
    F_hi(v) = sum_j K_8[i,j] E_hj(v)
    P(v | h) = sum_{k,i} a(k,i) F_hi(v).

Normalize each E before mixing. The joint factor for emitting y and
advancing to (l,m), conditional on (k,i), is

    sum_j K_8[i,j] E_hj(y) A_t[(k,i),(l,m)]
      = F_hi(y) A_t[(k,i),(l,m)].

The time transition starts at **(k,i)**. The auxiliary j disappears after
emission. Thus ordinary forward-backward uses F and the existing time
transition, which may depend on the observed y.

## Endpoint responsibilities

Let gamma_t(k,i) be the smoothed state posterior using F. Given i and the
observations, the future contributes the same factor for every j. Hence
the joint posterior mass for the two sites at this prediction is

    W_t[i,j] = (sum_k gamma_t(k,i)) K_8[i,j] E_hj(y) / F_hi(y).

Skip zero-posterior origins. The R15 emission objective uses column sums
of W_t as site weights; the HMM uses the original state and time-edge
posteriors. Sum W_t into W across predictions sharing Q and rho. With
N = sum_{i,j} W[i,j], the auxiliary walks contain 8N expected branch draws.

## Double the affine map

Keep the two one-step weights independent during differentiation:

    M_1 = c Q                 R_1 = rho I
    f_n(K) = K M_n + R_n.

Composing f_n with itself gives, for n = 1, 2, 4,

    M_{2n} = M_n M_n
    R_{2n} = R_n M_n + R_n
    K_8 = M_8 + R_8.                         (initial K = I)

There is a subtlety: this affine representation is correct on stochastic
rows, but **its unconstrained derivatives omit paths before a restart**.
For example, the last R_n term has discarded the entire first half. For
full EM counts, preserve its mass explicitly.

## Reverse doubling with the discarded mass restored

For a general row matrix K the restart contribution is
`diag(K 1) R_1`, where 1 is a column of ones and diag turns a vector into
a diagonal matrix. This multiplies the restart weight by the total weight
of all preceding paths from each origin. More generally use

    g_n(K) = K M_n + diag(K 1) R_n.

At stochastic parameters this agrees with f_n on stochastic inputs.
For independent weights, g_n(K) need not have the same row sums as K.
In particular, if M_n has unequal row sums, g_n composed with itself
need not have this two-matrix form. We only need its first differential
at the stochastic parameters, where every intermediate K has unit row
sums. The following correction lets us use the small affine tape above.

The missing first-order terms come from perturbations of the row masses
before each restart. We can count the omitted prefixes by
conditioning on the **last restart**. This gives a simple reverse pass
plus a forward occupancy sum, as follows.

### 1. Count the surviving suffix

Hold W fixed at the old parameters. For each positive endpoint probability
seed H[i,j] = W[i,j] / K_8[i,j]; set H to zero on impossible pairs, which
must have zero W. This is the derivative of `sum W log K_8`. Expanding an
endpoint probability into path weights shows why this seed works: each
path contributes its weight times H, and differentiating with respect to
a log weight multiplies that contribution by its number of occurrences.

Use bars for Frobenius adjoints. Seed barM_8 = barR_8 = H. For n = 4, 2, 1,
write U = barM_{2n}, V = barR_{2n} and take the two product rules:

    barM_n = U M_n^T + M_n^T U + R_n^T V
    barR_n = V M_n^T + V.

Then, with `.*` denoting entrywise multiplication,

    C_suffix = M_1 .* barM_1
    r_last   = rho trace(barR_1).

Indeed K_8 = M_1^8 + sum_{s=1}^8 rho M_1^{8-s}. The first term counts
all carries on paths without restart; each other term counts the restart
at step s and all carries after it. A carry landing on i still counts as
a Q edge. The restart branch contributes no Q edge.

### 2. Count the prefix before the last restart

For last restart at step s, the posterior mass by origin is

    b_s[i] = rho sum_j H[i,j] (M_1^{8-s})[i,j].

The first s-1 steps are independent of the endpoint and the specified
last restart given i. They therefore follow the original walk. Just before
step u their site distribution is row i of K_{u-1}. For u = 1,...,7 set

    w_u = sum_{s=u+1}^8 b_s                 (column vector)
    p_u = K_{u-1}^T w_u.

Add the expected branch counts at every such step:

    C_Q = C_suffix + sum_{u=1}^7 diag(p_u) M_1
    C_restart = r_last + rho sum_{u=1}^7 1^T w_u
    C_carry = sum_{a,b} C_Q[a,b].

These formulas use ordinary forward powers for the short prefix correction.
They include repeated restarts, even consecutive ones. As a check,
`sum_s 1^T b_s = r_last` and `C_restart + C_carry = 8N`: each path splits
into a prefix, its last restart and a suffix, or consists of eight carries.

## M-step

For shared free parameters the walk part of the expected complete log
likelihood is

    sum_{a,b} C_Q[a,b] log Q[a,b]
      + C_carry log(1-rho) + C_restart log rho.

Normalize each occupied row of C_Q to update Q and set rho to
`C_restart / (8N)` if learned and N is positive. Keep unidentified rows
or parameters unchanged. These are unregularized updates; the normalized
R15 emission objective remains a separate optimization.
