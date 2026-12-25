# R35 pre-training specification

To isolate R26's loss of source identity, replace its independent draw
with a state-dependent choice between carrying `(controller,site)` intact
and updating both via the existing T,S. Keep R15's emission unshrunk.
Use the same four observed lags as R26. Conditional on source a, sample
lag h from w, coordinate r from U[x_h], action m from G[r,a,:].
Action 0 uses A=T*S, action 1 uses I. This preserves stochasticity
without a row partition. The two branches overlap on self-transitions.
Both contributions must receive posterior credit.

Let `C[t,r] = sum_h w[h] U[x_th,r]`, `D_m=C G_m`.
For normalized filtered f and next scaled evidence g use

    f' = (f D_0) @ A + f D_1
    beta = D_0 * (g @ A.T) + D_1 * g
    N_A = A * ((f D_0).T @ g)
    L_0 = f * (g @ A.T); L_1 = f * g
    N_Gm = G_m * (C.T @ L_m)
    R = sum_m L_m @ G_m.T
    N_thr = w[h] U[x_th,r] R[t,r].

Adjacent vectors multiply pointwise. Sum N_thr into w,U. All transitions
use row-normalized counts with the R15 pseudocount and moving average.
Initialize identity near 5% with random source/coordinate variation.
Compare against R15, R26 and the same trained model forced to A only;
report posterior occupancy and lag mass. A carry preserves the latent
pair before the next observation; it cannot address arbitrary old keys.
Repeated transitions are only powerable when the operators match.

Companion notes: [query and EM](SRN-query.md), [reversibility and
ordered loops](SRN-reversible.md), [collapse diagnostics](SRN-collapse.md).
In the collapse note G denotes action 0 (update), whereas `hold[:,:,1]`
in code is the complementary probability of carrying the pair. The
alternative priors and permutations in those notes are research options.
