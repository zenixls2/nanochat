# R18–25: context-dependent latent transitions

Let `z=(k,i)` and `A[(k,i),(l,j)]=T[k,i,j]S[j,k,l]`. A dense product
correction to A requires a different row partition for each origin and
history. Instead use the positive factor
`C_t(a,b)=w[0]+q_t(b)/A(a,b)`, with

    q_t = sum_h w[h] U[x_{t-lag[h]}] V
    A_t(a,b) = A(a,b) C_t(a,b) = w[0] A(a,b) + q_t(b).

Here x_t is the observation just emitted, lags are 0, 1, 8 and 32,
and missing context uses BOS. All w,U,V rows are simplexes; w includes
the recurrent branch. Thus the product partition is one. Never evaluate
the ratio. This restricts the dynamic correction to rank one across origins
and rank at most R across token identities. The trainable R-dimensional
coordinates are shared across lags. An observed token selects neither
a hard state nor a hard branch. With fixed context the transition contracts
TV by at most w[0]; a long-range effect must come from rereading history
or persistent recurrent mass. This is a testable risk.

After emission, choose either the recurrent branch or a lag h and a
latent coordinate r, then draw the entire next controller/site pair
from V[r]. The complete likelihood is pi times the emission factors
and the selected `w[0] A(a,b)` or `w[h] U[x,r] V[r,b]` factors.
Keep R15's conditional emission but shrink its log gates toward zero
after GIS to limit direct local prediction (an experimental regularizer).

For normalized filtered row f_t and scaled next likelihood column
`g=E_{t+1} beta_{t+1}/scale_{t+1}`:

    prior_next = w[0] f_t A + q_t
    beta_t = w[0] A g + 1 (q_t g)
    recurrent counts = w[0] A .* (f_t^T g^T)
    lag counts(h,r,b) = w[h] U[x,r] V[r,b] g[b].

Sum recurrent counts into T,S. Sum lag counts into w,U,V, using `V g`
and the weighted coordinate sum to avoid materializing h by r by b.
Normalize each count row with pseudocounts. These are closed M-steps
for transition factors, with full forward/backward posterior. R15's
online statistics, clipping and shrinkage preclude an ascent guarantee.
Memory beyond R15 is O(batch*time*(states+lags*R)+vocab*R+R*states).

For a run of identical fixed affine updates `p -> p M + c`, compose
`(M,c)` then `(N,d)` as `(MN,cN+d)`. Binary powering is exact over
the reals; keep the input for replay. With intervening emissions use
ordered **unnormalized** operators `diag(E_t) A_t`, normalizing once
at the end. Reusing powers for unequal contexts is invalid. The pilot
tests fixed-loop composition separately; ordinary decoding uses a scan.
Measure final-token BPB after changing only positions at least 32 steps
back and after disabling the lag branch. Neither establishes reasoning.

### Interpreting the diagnostics

For normalized posteriors f and f' and two contexts x and x',

    TV(f A_x, f' A_x') <= w[0] delta(A) TV(f,f')
                          + sum_h w[h] TV(U[x_h] V, U[x'_h] V).

This follows by separating the two affine terms and using Dobrushin
contraction for the recurrent one. In particular the direct effect of
changing only the 32-step input is bounded by w[32]. A small lag weight
or nearly identical U rows can both suppress this signal. Observation
conditioning can amplify differences, so this is not a multi-step
posterior bound. In the reversal test x[:,1:32] is flipped with the final
31 inputs held fixed, affecting earlier filters as well as the lag-32
read. The ablation transfers lag-8 and lag-32 mass to the recurrent branch
before replaying the full prefix. It keeps normalization and weights of
the two nearest reads unchanged. Both scores use only 414 final tokens.
