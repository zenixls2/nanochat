# R46–54: ordered prefix reads at a fixed prediction position

Start with R15's joint prior over (controller, site). Before predicting
the target, store every **observed** ordered pair `(a_s,b_s)` = (previous
input, current input), using the first input twice at the left boundary.
This convention also works after left cropping. Predict before inserting
the target. All factors are learned on the training split.

For each route r, accumulate `Z_r=sum K[a_s,r]` and
`H_r=sum K[a_s,r] V[b_s,:]/Z_r`. Each row of `P=Q H` is stochastic.
At source site i draw a depth d from `C[i,0:4]`, then apply P d times.
The resulting site emits through R15; the original state updates through
R15's time transition. Within a position each step re-queries the same
causal memory from the current site. The memory contains directed pairs
so swapping successors is observable even with identical unigram counts.
Reordering complete pairs without changing their multiplicities remains
invisible to this read. V is a distribution over sites, not a token copier.

For observed emission e, compute `u_0=e, u_d=Q(H u_{d-1})`.
The outer HMM observes `o=sum_d C[:,d]*u_d`. Given smoothed source
mass W, let `f=W/o`. Depth credit is `f*C[:,d]*u_d`. Begin with
`g=f*C[:,3]`. For d=3,2,1 accumulate

    N_Q += Q * outer(g, H u_{d-1})
    L   += outer(g Q, u_{d-1})
    g    = f*C[:,d-1] + (g Q) H

The final emission credit is `g*e`. `H*L` counts route/destination
draws at a position. Distribute `L/Z` by reverse prefix summation,
multiply by K and V at each write, then sum over the other factor.
For each key the normalization exposure M is `K[a,r]` times the reverse
sum of `sum_j H[r,j] L[r,j]/Z[r]`, aggregated over writes keyed by a.
Hence the log-key score is `N_K-M`. The tangent upper bound on log Z
gives the multiplicative minorization step `K *= N_K/M` with fixed
posterior; use a damped ratio, positive smoothing and column rescaling.
Running statistics, finite precision, clipping and GIS preclude a global
online monotonicity claim. No backpropagation or path pruning is needed.

Depth zero keeps an identity route. P has rank at most the route count;
long powers can still contract. Initialize C near identity, use a weak
positive depth prior, and report learned usage alongside forced depths
0–3. Compare each depth with the previous depth using the same prior
filtered under the deployed model; a difference in log score estimates
predictive gain on this sample, not mutual information. Test remote
prefix swaps and a directed-edge reversal with identical endpoint and
token counts. Do not choose a checkpoint or depth from validation.
