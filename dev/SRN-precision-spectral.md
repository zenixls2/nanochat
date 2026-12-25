# R61 A–D/J: restart dynamics, spectral solves and exact path counts

This is a theory note. Freeze the observed context and parameters during
one solve. Use row distributions, column likelihoods and a finite
row-stochastic microstep kernel Q. The source p is a probability row.

## A. From restart to a resolvent

Let jumps occur at rate b >= 0 and resets to an independent draw from p
at rate a > 0. Over dt the probabilities of these events are b dt and
a dt to first order. On the probability simplex this gives

    dx/dt = b x(Q-I) + a(p-x) = a p - x H
    H = a I + b(I-Q).

The homogeneous Markov generator is b(Q-I) + a(1 p-I), where 1 is a
column of ones. The affine form uses x 1 = 1. In time units of 1/(a+b),
write rho = a/(a+b), c = 1-rho, M = I-cQ. Then

    x(t) = x(0) exp(-t M) + rho p integral_0^t exp(-s M) ds
    x* = p R,    R = rho M^{-1} = rho sum_{n>=0} c^n Q^n.

Indeed exp(-t M) = exp(-rho t) exp(ct(Q-I)); the second factor is a
Poisson mixture of stochastic powers. Thus x stays normalized and
nonnegative and ||x(t)-x*||_1 <= exp(-rho t) ||x(0)-x*||_1.
The inverse exists even for reducible or periodic Q. R is stochastic:
sample N with Pr(N=n)=rho c^n, take N jumps, then stop. The mean depth
is c/rho. Equivalently, observe the jump process at an independent
exponential time of rate a in physical units. Only the ratio b/a
affects equilibrium. At rho=1, R=I; rho=0 does not define this solve.

Unit Euler steps in scaled time give x_next = rho p + c x Q. Starting
at p, m steps give p times

    rho sum_{n=0}^{m-1} c^n Q^n + c^m Q^m.

This caps N at m; the endpoint TV error is at most c^(m+1) by coupling.
Finite elapsed time, finite Euler depth and equilibrium are distinct.

## B. Factorized spectral evaluation

Take the [R60](SRN-factor.md) joint state with axis sizes k_f and
S = product_f k_f. For synchronous jumps Q = tensor_product_f Q_f,
assume each Q_f has a positive detailed-balance law pi_f. Write

    D_f = diag(pi_f)
    D_f^(1/2) Q_f D_f^(-1/2) = U_f diag(lambda_f) U_f^T.

Detailed balance makes the left side real symmetric, so U_f is
orthogonal and all eigenvalues lie in [-1,1]. Symmetric stochastic
factors allow uniform pi_f. Let D and U be the corresponding tensor
products. On multi-index l the eigenvalue is q_l = product_f lambda_f[l_f].
Substitution in M gives

    d_l = rho + c(1-q_l),    h_l = rho/d_l
    p R = ((p D^(-1/2) U) .* h) U^T D^(1/2)
    R g = D^(-1/2) U (h .* (U^T D^(1/2) g)).

Here `.*` multiplies corresponding entries. For initial x(0)=p the
finite-time multiplier is h_l + (1-h_l) exp(-t d_l). Stationary modes
pass unchanged; other equilibrium gains lie in [rho/(1+c),1].
The shared random depth couples axes: generally h(product lambda_f)
differs from product h(lambda_f). Keep the full joint tensor.

For asynchronous jumps Q = sum_f w_f lift_f(Q_f), weights forming a
simplex, lift acts as identity on other axes. The same basis works with
q_l = sum_f w_f lambda_f[l_f]. Equivalently for independent continuous
rates b_f the physical denominator is a + sum_f b_f(1-lambda_f[l_f])
and the numerator is a. A general mixture requires a common eigenbasis
for this shortcut.

Apply each U_f to tensor fibers. Dense setup costs O(sum_f k_f^3);
each transform costs O(S sum_f k_f), with O(S + sum_f k_f^2) storage
including the multiplier table. Refresh affected decompositions after
parameter changes. These costs exclude the observation model.

## C. Nonsymmetric factors

Check detailed balance before assuming an orthogonal basis. For a
diagonalizable Q_f = V_f Lambda_f V_f^{-1}, the same scalar formula
works with right and inverse bases, potentially complex. Basis condition
numbers multiply across axes. Near a defective factor this can destroy
accuracy even though the stochastic solve itself is well conditioned.

A direct fallback uses complex Schur forms Q_f = U_f T_f U_f^* with
unitary U_f. The transformed product (or lifted sum) T is upper triangular
in lexicographic order. Solve y(I-cT)=rho p U by forward substitution
and return y U^*; solve the column system by back substitution. Each
pivot has modulus at least rho. Off-diagonal entries matter, including
for Jordan blocks. Naive substitution can cost O(S^2) even when entries
are generated on demand.

For large S use matrix-free iteration from A, applying Q by contractions;
for columns iterate z_next = rho g + c Q z. The row l1 and column
infinity errors contract by c. Restarted GMRES is another option; check
the original residual after any preconditioning. Small rho can make
fixed-point convergence slow. Neither method requires reversibility.

## D. Residual certificates and floating-point limits

For computed row u and column v define

    r = rho p - u M,               s = rho g - M v
    ||u-pR||_1 <= ||r||_1/rho,    ||v-Rg||_inf <= ||s||_inf/rho.

These follow from M^{-1}=R/rho. In particular the absolute error in
u g is at most ||g||_inf ||r||_1/rho. For positive approximate evidence
Zhat with absolute error bound delta < Zhat, the log error is at most
-log(1-delta/Zhat). Small absolute state errors can still dominate rare
observations. Check mass and negativity separately; after clipping or
renormalization recompute the residual for the returned vector.

Evaluate residuals independently via the original factors in higher
precision. For example, assume exact stored stochastic inputs, no
overflow or underflow, round-to-nearest unit roundoff eps, and ordinary
dot products. Put gamma_m = m eps/(1-m eps) for m eps < 1. Each axis
multiply has componentwise absolute error bounded by gamma_k_f times
the corresponding absolute-input product. By positivity and row mass
preservation, the synchronous product error in row l1 is at most

    eta ||u||_1,    eta = product_f (1+gamma_k_f) - 1.

For rhat computed as `(rho*p - u) + c*fl(uQ)` a conservative allowance is

    B = c eta ||u||_1
        + gamma_3 (rho ||p||_1 + ||u||_1 + c(1+eta)||u||_1).

Use (||rhat||_1+B)/rho, with upward bounds for norm reductions if a
rigorous certificate is needed. The column analogue uses infinity norms.
Per-iteration perturbations bounded by tau accumulate to at most
tau(1-c^m)/rho after m steps. Further iterations cannot guarantee
arbitrary precision at fixed roundoff.

Account separately for input rounding: if the implemented matrix is
M+E and RHS is shifted by e, add ||e||_1 + ||u||_1 ||E||_inf to the
row residual budget (matrix infinity norm is maximum absolute row sum).
In particular storing c as 1 can erase the restart. Form d_l as in B,
retain rho explicitly, and use higher precision for near-unit products:
an eigenvalue error Delta q changes the gain relatively by at most
c |Delta q|/(d_l-c |Delta q|) when the denominator is positive.
The reversible similarity scaling can amplify Euclidean errors by
sqrt(max pi/min pi) for joint pi. A residual in transformed coordinates
alone can therefore misstate accuracy in probability space.

## J. Exact EM counts by implicit differentiation

Use the geometric path augmentation in A. For one occurrence of R let
p and g >= 0 be fixed external forward and backward messages with
Z = p R g > 0. For a time transition g includes destination evidence
and future likelihood. For an auxiliary emission g is the normalized
site likelihood; fold origin-dependent future weights into p if the
time chain stays at the origin. Rescaling either message cancels.

Set x=pR and z=Rg. Differentiate M R = rho I with rho and c fixed,
treating edge weights as independent before enforcing row constraints:

    dR = c M^{-1} (dQ) R
    d log Z = c/(rho Z) x (dQ) z
    C_ij = Q_ij partial_{Q_ij} log Z = c x_i Q_ij z_j/(rho Z).

Each path monomial contains one edge factor per traversal. Its log-weight
derivative counts repeated visits; geometric tails justify summing the
derivatives locally for c<1. Thus C is the posterior expected traversal
count, with structural zeros kept zero. This avoids differentiating
eigenvectors, even at repeated eigenvalues. Posterior start and stop
masses are p_i z_i/Z and x_i g_i/Z. Incoming counts plus starts equal
outgoing counts plus stops at every site by the two linear systems.
For g=1 the total count is c/rho; conditioning generally changes it.

For synchronous factors propagate x through axes before f to obtain L,
and pull z back through axes after f to obtain H_f. Flatten the other
axes into rows, leaving axis f in columns. The product rule gives

    C_f = c/(rho Z) Q_f .* (L^T H_f).

Each factor counts every jump once. For asynchronous factors use x and
z directly in the flattening and multiply by w_f; factor totals then
sum to the jump total and give mixture responsibilities. Sum counts
over occurrences at the old parameters. Normalize free transition rows,
retaining unexposed rows. Reversibility, symmetry or parameter tying
requires a constrained M-step maximizing sum C_f log Q_f; independent
row updates need not preserve those constraints.

With B paths and total expected jumps J (count synchronous jumps only
once), the stopping objective is B log rho + J log(1-rho), giving
rho_new = B/(B+J) for B>0. This counts one stop per geometric path.
It excludes any discarded history before the last reset. The
[eight-step restart model](SRN-restart-em.md) has a different latent
history and needs its own branch counts. All identities here concern
exact solves; approximate messages and finite precision can perturb
counts and invalidate exact EM ascent.
