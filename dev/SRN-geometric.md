# R68G: R61 depth and online updates on the R68 backbone

Replace both the sampled/fixed read depth and the outer single step.
Use two independent geometric depths (one per read, one per gap), each
shared across all coordinates in its operator. R61 originally had only
the gap operator. For either row kernel P, set rho=.5 and q=1-rho:

    C = rho (I-qP)^-1, D = C P, dD = C dP C / rho.

Both training and prediction use five affine doublings, returning
S32+H32 for C with the tail at 32. The prior mean is two steps, not
32. Infinite-law edge counts on this approximation are approximate EM.
For summed outer endpoint counts X, recover one-step edge counts
P * (C.T @ (X/D) @ C.T)/rho before splitting by shared/write routes.

For the read, G=.875 I+.125 QH, P=G diag(s)/Z, Z=G s. Let e be the
observed emission likelihood by final site, W the smoothed entrance
mass, f=W/(D e), L=f C/rho, r=C e. Credit the final emission with
(f D)*e, not the occupancy over all intermediate reads. Accepted
counts are diag(L) P diag(r); source totals are L*(P r). Expected
rejections before acceptance at each source are the source totals
times G diag(1-s)/Z. Contract accepted and rejected proposal counts
through QH with two low-rank products, then reverse the causal prefix
sums for key and value counts. No clock learning or sampled depths.

No R59 EMA, including acceptance. Current-batch categorical estimates
with .001 pseudocounts are interpolated at eta=.1(1+step/128)^(-.55).
Emission and gate ratios use R61 centered GIS with epsilon .5, ±7
log bounds and four active feature units. R61 had no QKV or acceptance:
use the same damped categorical update for Q,V and Bernoulli acceptance;
keys use a damped log count/exposure ratio re-normalized per key row.
Key row scale cancels in prefix normalization. No global ascent claim.
