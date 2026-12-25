# R36–45: a fixed-position auxiliary loop

Before training: keep R15's time filter. For observation t, let i be
the incoming site. Each inner step either advances via Q or resets to
this same i. Thus `K_0=I; K_{l+1}=K_l M+C`, with `M=(1-rho)Q`,
`C=rho I`. Eight steps use three doublings `(M²,CM+C)`. Clock t moves
only after scoring. Keep the controller and i for time inference; the
temporary destination j is marginalized. This preserves dependence
on the input even when the inner kernel mixes. It does not recover
information already lost by the time filter.

In the optional memory arm, a site-specific router W chooses the loop
or one of four causal reads. To keep exact categorical M-steps, use a
fixed positive token partition `key(x,r)=1+7[x mod 4=r]`. This is a
deliberately crude addressing prior, not a learned semantic key. Train
the query router and value V from scratch. For each read r, maintain
`H_tr = sum_{s<=t} key(x_s,r) V[x_s,:] / Z_tr` with Z the key sum,
including BOS in the shifted inputs x. No historical position is pruned.

    L_t(i,j) = W_i0 K_ij + sum_r W_ir H_trj
    e_tj = B[j,y_t]/Z_emission[t,j]
    d_ti = sum_j L_t(i,j)e_tj

The common observed gate cancels in posterior ratios. Run the scaled
time forward/backward with d. Write `f_ti=gamma_ti/d_ti`. The emission
posterior is `e_tj sum_i f_ti L_t(i,j)`. Endpoint credit divided by K
is `(f W_0)^T e`. Router credits are W times the corresponding summed
branch likelihood times f. V receives for each source s its own row
times the sum over r of key(x_s,r) times the reverse cumulative sum
over t>=s of `e_tj (f_t W_r) / Z_tr`. For the loop-only control W_0=1.

To recover sufficient statistics without enumerating histories, send
endpoint credit D to both final affine factors. A doubling with incident
credits F,G passes `F M^T + M^T F + C^T G` to M and `G M^T+G` to C.
Multiply resulting credits by the corresponding base factors for the
surviving suffix. Restore draws before the last reset using the
[prefix occupancy correction](SRN-restart-em.md). Row-normalize
advance counts for Q and normalize total advance/reset counts for the
two clock probabilities. This is the reverse sum-product count recursion;
no autograd or gradient optimizer. Online averaging and GIS retain R15's
limitations. Replay requires original input, weights and clock schedule.

Compare both arms at 1024 updates. Run full CORE on the memory arm
regardless of validation order. Reuse R34 paired swaps. Measure frozen
interventions without retraining; these do not identify training effects.
