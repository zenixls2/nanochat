# R60: EM for categorical product emissions

Research note. In the [conditional emission](SRN-emission.md), each site
normalizes its own product over the vocabulary **before** mixing sites.
That normalization changes both posterior inference and the M-step.

## Model and E-step

At position t let h_t be the observed prefix, y_t the target, and i the
latent site. Index positive categorical rows by j. Let x_tij count uses
of row j in this emission. For the basic model, activate B[i,:] and one
G_r[c_r(h_t),:] per context channel. This notation also allows several
state factors, tied rows and fixed nonnegative gate exponents:

    F_j(v) = softmax(theta_j)(v)
    U_ti(v) = product_j F_j(v)^x_tij
    Z_ti = sum_v U_ti(v)
    E_ti(v) = U_ti(v) / Z_ti.

Use E_ti(y_t) in the forward and backward recursions. Freeze the old
smoothed occupancy gamma_ti = Pr(i_t=i | full observations, old parameters),
summing out controllers when they share the emission. For an independent
site draw with prior a_ti this reduces to normalizing a_ti E_ti(y_t) over i.
Dropping Z_ti would bias these weights toward sites with larger overlap
between factors. Assume emission parameters are separate from transitions;
shared parameters require the other affected terms of Q as well.

## Exact objective and M-step

With fixed x, the emission auxiliary function is

    Q = sum_ti gamma_ti [sum_j x_tij log F_j(y_t) - log Z_ti].

Each row's log-softmax offset is constant across candidate tokens, so it
cancels exactly against the same offset in log Z_ti. Define

    s_ti(v) = sum_j x_tij theta_j(v)
    C_jv = sum_ti gamma_ti x_tij 1[y_t=v].

Then E_ti = softmax(s_ti), and

    Q = sum_jv C_jv theta_j(v) - sum_ti gamma_ti logsumexp_v s_ti(v)
    dQ/dtheta_j(v) = C_jv - sum_ti gamma_ti x_tij E_ti(v).

For B the second term sums over positions for that site; for a context
row it sums over **all** sites at positions selecting that address.
The model counts depend on every co-active row. For any direction d,

    D²Q[d,d] = -sum_ti gamma_ti Var_{v ~ E_ti}(sum_j x_tij d_j(v)) <= 0.

Thus the exact M-step solves a concave maximization: match observed and
model counts simultaneously, then normalize each fitted logit row with
softmax. Any finite stationary point is global. Fixing a reference token
removes row shifts; offsets transferable between always co-active factors
can still leave multiple solutions. Separable data may admit only a
supremum at diverging logits. A quadratic penalty yields a finite optimum
for a changed, penalized objective.

For GEM, compute the gradient g at the current logits and backtrack from
a positive step eta until

    Q(theta + eta g) >= Q(theta) + alpha eta ||g||²,   0 < alpha < 1.

Stop at zero gradient. One accepted step suffices; block updates work
with the same check and freshly evaluated block gradients. Keep gamma
fixed throughout. With an exact E-step and nondecreasing remaining Q
terms this gives the usual EM likelihood guarantee. Stale online counts
or a minibatch acceptance check do not imply full-data monotonicity.

If x depends on learned gate parameters phi, cancellation still holds
for token-independent exponents. The additional derivative is

    dQ/dphi = sum_tij gamma_ti (dx_tij/dphi)
              [theta_j(y_t) - sum_v E_ti(v) theta_j(v)].

Joint concavity generally fails. Recompute gates for each candidate and
check the actual Q increase. If gates are categorical rows G selected by
fixed prefix addresses, the ordinary row gradient already covers them.

## Counterexample: normalized counts decrease likelihood

One site, one constant address, two tokens observed three times and once.
Start with B=(3/4,1/4), G=(1/2,1/2). The product emits (3/4,1/4), the
empirical optimum. Normalizing the counts separately for both rows sets
both to (3/4,1/4), hence E=(9/10,1/10). The likelihood ratio is

    (0.9/0.75)^3 (0.1/0.25) = 0.6912 < 1.

There is no posterior uncertainty here. Even with G fixed and positive,
the single-address optimum for B is proportional to empirical frequency
divided by G, illustrating why ordinary counts alone fail.

## Cost and an alternative with count updates

For K sites, T positions, vocabulary size V and R active rows per pair,
direct evaluation costs O(T K R V) per objective/gradient pass. Group
identical activation patterns and sum their occupancies to evaluate each
partition once. With M distinct context tuples in the basic model, build
D[m,v] as the product of selected gates and compute Z = B D^T. Let W[i,m]
be summed occupancy and A = W / Z elementwise. Expected B counts are
B multiplied elementwise by A D; expected context counts are D multiplied
elementwise by A^T B, then summed by channel address. This costs
O(M R V + K M V) after aggregation. Tile contexts to bound memory and
use logsumexp for extreme products. When M approaches T, grouping saves
little. A factorial latent state can have exponentially many tuples:
the joint normalizer generally couples the factors, so individual state
marginals alone need not suffice.

Alternatively draw a component r (site row or context channel) with
categorical weights pi[b(t,i),r] for a fixed prefix/site address b:

    E_ti(v) = sum_r pi[b(t,i),r] F_{j(t,i,r)}(v)
    w_tir = gamma_ti pi_old[b(t,i),r] F_old_{j(t,i,r)}(y_t) / E_old_ti(y_t).

Use this mixture's own E-step. Accumulate w by (row, observed token) for
F and by (address, component) for pi. Row-normalize each table, retaining
old rows with zero total. These are exact augmented EM updates for
separate free categorical tables. Only observed-token lookups are needed
per pair after row normalization. The tradeoff is expressive: each mixture
lies in the convex hull of its active rows, whereas a product can sharpen
agreement beyond every individual row.
