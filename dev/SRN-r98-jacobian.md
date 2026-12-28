# R98: Jacobian of joint attention and belief transport

Analytic design note. Each position carries a row distribution `b` on
`00,01,10,11` and a shared vector `h`. Use incoming states throughout a
read. For one head, on a fixed nonempty set of visible keys, write

    r_i = R(h_i)                         M_ab = exp(theta_ab)
    Z_ij = b_i M b_j^T                   s_ij = c_ij(r) + log Z_ij
    p_i = softmax(s_i)                   o_i = sum_j p_ij v_j(r)
    T_i = row_softmax(L(r_i,o_i))        b_i' = b_i T_i
    h_i' = F(h_i,o_i).

`c` includes ordinary content scores and fixed biases. No belief features
enter Q, K, V, residuals or the vector update directly. For multiple heads
concatenate reads and apply the output projection before transport. Treat
frozen history as constant when differentiating the current step.

## Exact differential

For tangent perturbations `db_i 1 = 0` and finite logits,

    ds_ij = dc_ij + (db_i M b_j^T + b_i M db_j^T)/Z_ij
                  + sum_ab w_ijab dtheta_ab
    w_ijab = b_ia M_ab b_jb / Z_ij
    do_i = sum_j p_ij [dv_j + (v_j - o_i) ds_ij]
    dL_i = L_r dr_i + L_o do_i
    dT_i[a,:] = dL_i[a,:] (diag(t_a) - t_a^T t_a),  t_a = T_i[a,:]
    db_i' = db_i T_i + b_i dT_i
    dh_i' = F_h dh_i + F_o do_i.

Subscripts denote derivative operators; add direct parameter variations
when training. Both endpoint terms apply to a self edge. `w` sums to one,
so a common shift of theta cancels in attention. The transition differential
has zero row sums, preserving tangency. With `A=D_h o`, `B=D_b o` over
all positions, `P db = (db_i T_i)_i`, `C dr = (b_i D_r T_i[dr_i])_i`
and `D do = (b_i D_o T_i[do_i])_i`, the step Jacobian is

    J = [ F_h + F_o A      F_o B ]
        [ C R_h + D A      P + D B ].

Thus even with `h` fixed, the belief Jacobian includes feedback through
the read. Across steps compose in temporal order; reverse mode uses the
transposed product and sums parameter contributions at tied uses.

## Sufficient stability bounds

Use maximum over positions of row L1 for beliefs and vector L2 for reads
and hidden states. Let `m=min M`, `u=max M`, `k=u/m`. Then `m ≤ Z ≤ u`.
For any zero-sum row `x`, `|x y| ≤ ||x||_1 range(y)/2` by subtracting
the midrange. Applying this to both endpoints gives

    ||d_b s||_inf ≤ (k-1) ||db||
    ||B|| ≤ max_ij ||v_j-o_i||_2 (k-1).

For several heads combine their bounds in quadrature and multiply by
the projection norm. A large theta range can make this estimate loose.
For each stochastic matrix the tangent L1 gain is the Dobrushin coefficient
`delta(T)=max_ac ||T[a,:]-T[c,:]||_1/2`: normalize positive and negative
parts of a tangent vector to two mixtures of rows; a pair of point masses
attains the maximum. Hence `||P|| ≤ d=max_i delta(T_i) ≤ 1`. If every
entry is at least `epsilon`, common mass gives `d ≤ 1-4 epsilon`.
Also `||dt_a||_1 = E_t |dL - E_t dL| ≤ std_t(dL) ≤ range(dL)/2`,
so logit derivative bounds in max norm carry over to `C,D`.

For fixed hidden inputs `d + ||D|| ||B|| < 1` suffices for local belief
contraction. For the full recurrence bound the two perturbation norms
componentwise by multiplying their previous values by

    G = [ ||F_h|| + ||F_o|| ||A||     ||F_o|| ||B|| ]
        [ ||C|| ||R_h|| + ||D|| ||A|| d + ||D|| ||B|| ].

A common upper bound G with spectral radius below one gives geometric
decay in a weighted max norm (choose weights `(I-G)^(-1) 1`). Uniform
bounds along connecting segments extend the differential estimate to
finite differences. Residual paths can defeat this certificate. Simplex
invariance alone bounds masses, not sensitivities. Individual step spectra
cannot certify arbitrary products; failure of the bound proves no instability.

## Exact neutral start and gradient starvation

Initialize every theta entry to zero. Elementwise exponentiation gives
the all-ones matrix, so `Z=1`, `log Z=0`, `B=0` for every normalized
belief. More generally identical columns give a query-only offset, which
softmax removes. For exact zero in floating point at initialization use

    log1p(b_i expm1(theta) b_j^T)

with elementwise `expm1` and ordinary differentiation. This uses the
unit-mass identity; maintain normalized rows. Avoid a constant-zero branch
that discards the theta derivative. For very negative logits cancellation
can round the argument to -1; away from initialization use a stable
positive sum or log-sum-exp with zero masses handled explicitly. Equality
to baseline vector outputs assumes identical vector weights, masks, history,
random draws and arithmetic; kernel changes can affect rounding.

For a vector-only loss let `g_i` be the total adjoint of the head read.
At neutrality the local theta contribution is

    sum_ij p_ij <g_i,v_j-o_i> b_i^T (b_j - sum_k p_ik b_k).

This follows by centering the key factor since the scalar coefficients
sum to zero per query. Theta can learn immediately from variation in
visible beliefs correlated with useful value differences. A constant
belief across visible keys, one visible key, identical values, or exact
cancellation can give zero gradient. With identical beliefs everywhere
at every read, training can remain stuck if symmetry persists.

At this start the upper-right block vanishes at every step: a vector-only
loss gives zero gradient to belief-only seed and transition parameters.
Shared parameters may still learn via the vector path. To keep the first
theta update possible, seed with small distinct input-dependent logits
and preserve diversity, e.g. initialize `L=lambda I` with finite positive
lambda and zero dynamic contribution. Then

    T = alpha I + (1-alpha) 11^T/4,   alpha = (exp(lambda)-1)/(exp(lambda)+3).

Differences decay as `alpha^n` under this fixed transport. Zero logits
erase diversity in one update; very large lambda suppresses softmax
derivatives. Exact identity requires boundary probabilities or a separate
copy mechanism. Neutrality concerns vector behavior, not frozen beliefs.
For factorized dynamic logits avoid zeroing both factors, which kills
both first derivatives even after feedback opens.

Near neutrality `k-1 = exp(range(theta))-1`, so the direct belief-to-read
gain is at most first order in logit spread for bounded values. Long
products, saturated attention, small source masses and detached history
can further change credit assignment. These are conditional bounds and
gradient identities; they guarantee neither symmetry breaking nor useful
learning. Auxiliary belief losses or direct belief readouts change the
starvation argument.
